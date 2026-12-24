# Read one cell from an Omega Centauri file (Bioconductor rhdf5). Arrays are indexed [x, y, z], 1-based.
# Voxels that were not stored are NA. Example: cell <- read_cell("part.h5", "cell id")
.omegacen_dither <- function(key, position) {  # 32-bit arithmetic in doubles; see dither.py
  xor <- function(a, b) bitwXor(a %/% 65536, b %/% 65536) * 65536 + bitwXor(a %% 65536, b %% 65536)
  times <- function(a, b) (((a * (b %/% 65536)) %% 65536) * 65536 + a * (b %% 65536)) %% 4294967296
  mix <- function(x) {
    x <- times(xor(x, x %/% 2^17), 3982152891)
    x <- times(xor(x, x %/% 2^11), 2890668881)
    x <- times(xor(x, x %/% 2^15), 830770091)
    xor(x, x %/% 2^14)
  }
  (mix(xor(mix(xor(position, key[1])), key[2])) + 0.5) / 4294967296 - 0.5
}

read_cell <- function(path, id) {
  h5 <- function(name, ...) rhdf5::h5read(path, name, bit64conversion = "double", ...)
  cells <- h5("cells")
  i <- match(id, cells$id)
  if (is.na(i)) stop("cell not found: ", id)
  dims <- rev(as.integer(cells$shape_zyx[, i]))
  part <- function(name, start, n) {
    force(start); force(n)  # otherwise R would read them while this file is already open
    as.vector(h5(name, start = start + 1, count = n))
  }
  items <- function(group) {
    x <- rhdf5::h5ls(path, recursive = 2)
    x$name[x$group == paste0("/", group)]
  }
  start <- function(group, name) h5(paste0(group, "/", name, "/start"))[i]
  bits <- function(name) {
    n <- prod(dims)
    b <- matrix(as.integer(intToBits(part(paste0("masks/", name, "/values"), start("masks", name), ceiling(n / 8)))), 32)
    array(as.vector(b[8:1, ])[seq_len(n)] == 1L, dims)
  }
  keep <- function(group) Filter(function(n) start(group, n) >= 0, items(group))
  masks <- sapply(keep("masks"), bits, simplify = FALSE)
  images <- sapply(keep("images"), function(name) {
    a <- array(NA_real_, dims)
    values <- paste0("images/", name, "/values")
    about <- rhdf5::h5readAttributes(path, values)
    step <- as.numeric(about$step)
    v <- part(values, start("images", name), cells$voxel_count[i])
    if (isTRUE(about$dither == 1)) v <- v - .omegacen_dither(h5(paste0("images/", name, "/key"))[, i], which(masks$support) - 1)
    a[masks$support] <- v * (if (step > 0) step else 1)
    a
  }, simplify = FALSE)
  features <- NULL
  if ("features" %in% rhdf5::h5ls(path, recursive = FALSE)$name) {
    features <- as.vector(h5("features/values", index = list(NULL, i)))
    names(features) <- h5("features/names")
  }
  list(images = images, masks = masks, features = features, spacing_xyz_um = rev(cells$spacing_zyx_um[, i]))
}
