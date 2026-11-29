// Intersect source faces with selected voxel boxes, keeping each polygon's owner.
// Standard input per part: cell count, face count, cells, then 3 x 9 floats per face.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
using Vertex = std::array<double,9>; // grid coordinates, unnormalised shading normal, colour
using Polygon = std::vector<Vertex>;

uint64_t key(int x,int y,int z) {
    return uint16_t(x) | (uint64_t(uint16_t(y))<<16) | (uint64_t(uint16_t(z))<<32);
}
Polygon cut(const Polygon &in, int axis, double wall, int sign) {
    Polygon out;
    if (in.empty()) return out;
    Vertex a=in.back();
    for (const auto &b:in) {
        double da=sign*(a[axis]-wall), db=sign*(b[axis]-wall);
        if ((da<0 && db>0) || (da>0 && db<0)) {
            Vertex p;
            for (int i=0;i<9;++i) p[i]=a[i]+da/(da-db)*(b[i]-a[i]);
            p[axis]=wall;
            out.push_back(p);
        }
        if (db>=0) out.push_back(b);
        a=b;
    }
    return out;
}

int main() {
    uint32_t count, faces;
    while (fread(&count,4,1,stdin)==1 && fread(&faces,4,1,stdin)==1) {
        std::unordered_map<uint64_t,uint32_t> cells;
        for (uint32_t i=0;i<count;++i) {
            int32_t cell[4];
            if (fread(cell,sizeof(cell),1,stdin)!=1) return 1;
            cells.emplace(key(cell[0],cell[1],cell[2]),cell[3]);
        }
        for (uint32_t f=0;f<faces;++f) {
            Polygon tri(3);
            for(auto &v:tri) {
                float values[9];
                if(fread(values,sizeof(values),1,stdin)!=1) return 1;
                std::copy(values,values+9,v.begin());
            }
            double n[3];
            int axis=0;
            for(int i=0;i<3;++i) {
                int j=(i+1)%3,k=(i+2)%3;
                n[i]=(tri[1][j]-tri[0][j])*(tri[2][k]-tri[0][k])-
                     (tri[1][k]-tri[0][k])*(tri[2][j]-tri[0][j]);
                if(std::abs(n[i])>std::abs(n[axis])) axis=i;
            }
            if(std::abs(n[axis])<1e-12) continue;
            int a=(axis+1)%3,b=(axis+2)%3,grid[3],lo[3],hi[3];
            for(int j=0;j<3;++j) {
                lo[j]=std::floor(std::min({tri[0][j],tri[1][j],tri[2][j]}));
                hi[j]=std::floor(std::max({tri[0][j],tri[1][j],tri[2][j]}));
            }
            const double slopeA=n[a]/n[axis],slopeB=n[b]/n[axis];
            const double span=(std::abs(slopeA)+std::abs(slopeB))*.5;
            for(grid[a]=lo[a];grid[a]<=hi[a];++grid[a])
            for(grid[b]=lo[b];grid[b]<=hi[b];++grid[b]) {
                double z=tri[0][axis]-slopeA*(grid[a]+.5-tri[0][a])-slopeB*(grid[b]+.5-tri[0][b]);
                int end=std::min(hi[axis],int(std::floor(z+span+1e-8)));
                for(grid[axis]=std::max(lo[axis],int(std::floor(z-span-1e-8)));grid[axis]<=end;++grid[axis]) {
                    auto cell=cells.find(key(grid[0],grid[1],grid[2]));
                    if(cell==cells.end()) continue;
                    Polygon poly=tri;
                    for(int j=0;j<3 && poly.size()>=3;++j) {
                        poly=cut(poly,j,grid[j],1);
                        poly=cut(poly,j,grid[j]+1,-1);
                    }
                    if(poly.size()<3) continue;
                    uint8_t size=poly.size();
                    fwrite(&cell->second,4,1,stdout);
                    fwrite(&size,1,1,stdout);
                    for(const auto &v:poly) {
                        uint8_t packed[9];
                        for(int j=0;j<3;++j) {
                            packed[j]=std::lround(std::clamp(v[j]-grid[j],0.,1.)*255);
                            packed[j+3]=int8_t(std::lround(std::clamp(v[j+3],-1.,1.)*127));
                            packed[j+6]=std::lround(std::clamp(v[j+6],0.,255.));
                        }
                        fwrite(packed,9,1,stdout);
                    }
                }
            }
        }
    }
    return ferror(stdin)||ferror(stdout);
}
