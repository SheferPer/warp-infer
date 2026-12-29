#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Writes raw floats to $WARP_DUMP_DIR/<name>.bin; does nothing when the variable is not set.
inline void dump_floats(const char* name, const std::vector<float>& data)
{
    const char* dir = std::getenv("WARP_DUMP_DIR");
    if(!dir)
        return;
    std::string path = std::string(dir) + "/" + name + ".bin";
    FILE* file = std::fopen(path.c_str(), "wb");
    bool ok = file && std::fwrite(data.data(), sizeof(float), data.size(), file) == data.size();
    // fclose flushes, so a full disk may only show up here.
    if(file && std::fclose(file) != 0)
        ok = false;
    if(!ok)
    {
        printf("cannot write %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
}
