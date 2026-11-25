module JFLIMBioformatsExt

using JFLIM, BioformatsLoader

function JFLIM.load_sdt(fn)
    BioformatsLoader.init(); # Initializes JavaCall with opt and classpath
    nsets = get_num_sets(fn * ".sdt")
    dat = []
    for n in 1:nsets
        println("Loading set $n of $nsets")
        push!(dat, bf_import(fn * ".sdt", order="XYZCT", subset=n)[:,:,:,:,1])
    end
    data = cat(dat..., dims=5); # fix some strange bug in the data load algorithm
    return data
end

end
