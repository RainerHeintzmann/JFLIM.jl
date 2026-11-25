export load_sdt, load_old_sdt

"""
    load_sdt(fn)

Loads a Becker & Hickl `.sdt` file (`fn` without the extension) with all its sets (e.g. ISM
detector elements) along dimension 5. Needs `using BioformatsLoader` (package extension; the
Bio-Formats jar is downloaded at runtime).
"""
function load_sdt end

function load_old_sdt(fn, sz, stri=1024)
    fd = open(fn)
    dat = read(fd)
    close(fd)
    mylen = size(dat)[1]
    spectra = (mylen ÷ (stri*2))
    start = mylen -  spectra * stri * 2
    datr = reinterpret(UInt16, dat[start+1:end])
    data = reshape(datr, (stri, sz[1], sz[2], sz[3]))
    datp = permutedims(data, (2, 3, 4, 1))
    return datp
end
