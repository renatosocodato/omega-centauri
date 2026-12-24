# Read one cell from an Omega Centauri file (HDF5.jl). Arrays are indexed [x, y, z], 1-based.
# Voxels that were not stored are NaN. Example: cell = read_cell("part.h5", "cell id")
using HDF5

function _dither(key, position)  # see dither.py
    function mix(x::UInt32)
        x = (x ⊻ (x >> 17)) * 0xed5ad4bb
        x = (x ⊻ (x >> 11)) * 0xac4c1b51
        x = (x ⊻ (x >> 15)) * 0x31848bab
        x ⊻ (x >> 14)
    end
    (mix(mix(UInt32(position) ⊻ UInt32(key[1])) ⊻ UInt32(key[2])) + 0.5) / 2.0^32 - 0.5
end

function read_cell(path, id)
    h5open(path, "r") do h
        cells = read(h["cells"])
        i = findfirst(==(id), cells["id"])
        i === nothing && error("cell not found: $id")
        dims = Tuple(reverse(Int.(cells["shape_zyx"][:, i])))
        start(group, name) = Int(h["$group/$name/start"][i])
        stored(group) = [n for n in keys(h[group]) if start(group, n) >= 0]
        masks = Dict(map(stored("masks")) do name
            n, s = prod(dims), start("masks", name)
            bytes = h["masks/$name/values"][s+1:s+cld(n, 8)]
            name => reshape(Bool[(bytes[(k >> 3) + 1] >> (7 - (k & 7))) & 1 for k in 0:n-1], dims)
        end)
        images = Dict(map(stored("images")) do name
            d, s = h["images/$name/values"], start("images", name)
            step = read_attribute(d, "step")
            a = fill(NaN, dims)
            v = Float64.(d[s+1:s+Int(cells["voxel_count"][i])])
            if haskey(attributes(d), "dither") && read_attribute(d, "dither") == 1
                key = h["images/$name/key"][:, i]
                v .-= [_dither(key, k - 1) for k in findall(vec(masks["support"]))]
            end
            a[masks["support"]] = v .* (step > 0 ? step : 1.0)
            name => a
        end)
        features = haskey(h, "features") ? Dict(zip(read(h["features/names"]), h["features/values"][:, i])) : Dict{String,Float32}()
        (; images, masks, features, spacing_xyz_um = reverse(cells["spacing_zyx_um"][:, i]))
    end
end
