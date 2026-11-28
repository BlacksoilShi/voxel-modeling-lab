#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <vector>
using Point=std::array<float,3>;
using Face=std::array<uint32_t,3>;
int main(int argc,char** argv){
 if(argc!=4)return 2;
 const int scale=std::atoi(argv[3]);
 if(scale!=4 && scale!=8)return 2;
 auto file=fopen(argv[1],"rb");if(!file)return 3;
 uint32_t sizes[2];if(fread(sizes,4,2,file)!=2)return 4;
 std::vector<Point> points(sizes[0]);std::vector<Face> faces(sizes[1]);
 if(fread(points.data(),sizeof(Point),points.size(),file)!=points.size()||fread(faces.data(),sizeof(Face),faces.size(),file)!=faces.size())return 5;
 fclose(file);
 Point lo=points[0],hi=lo;for(auto &v:points)for(int k=0;k<3;k++){lo[k]=std::min(lo[k],v[k]);hi[k]=std::max(hi[k],v[k]);}
 int y0=std::floor(lo[1]*scale)-1,z0=std::floor(lo[2]*scale)-1;
 int ny=std::ceil(hi[1]*scale)-y0+2,nz=std::ceil(hi[2]*scale)-z0+2;
 std::vector<std::vector<double>> hits(size_t(nz)*ny);
 for(const Face &f:faces){
  auto a=points[f[0]],b=points[f[1]],c=points[f[2]];
  double by=b[1]-a[1],bz=b[2]-a[2],cy=c[1]-a[1],cz=c[2]-a[2],det=by*cz-bz*cy;
  if(std::abs(det)<1e-12)continue;
  for(int z=std::ceil(scale*std::min({a[2],b[2],c[2]})-.5);z<=scale*std::max({a[2],b[2],c[2]})-.5;z++)
   for(int y=std::ceil(scale*std::min({a[1],b[1],c[1]})-.5);y<=scale*std::max({a[1],b[1],c[1]})-.5;y++){
    double py=(y+.500001)/scale-a[1],pz=(z+.500003)/scale-a[2];
    double u=(py*cz-pz*cy)/det,v=(by*pz-bz*py)/det;
    if(u>=0&&v>=0&&u+v<1)hits[(z-z0)*ny+y-y0].push_back(a[0]+u*(b[0]-a[0])+v*(c[0]-a[0]));
   }
 }
 auto out=fopen(argv[2],"wb");if(!out)return 6;
 for(int z=0;z<nz;z++)for(int y=0;y<ny;y++){
  auto &h=hits[z*ny+y];std::sort(h.begin(),h.end());int last=-32000,end=-32000;
  for(size_t i=1;i<h.size();i+=2){int a=std::ceil(scale*h[i-1]-.5),b=std::ceil(scale*h[i]-.5);if(b<=a)continue;
   if(a<=end)end=std::max(end,b);else{if(end>last){int16_t row[4]={(int16_t)last,(int16_t)(end-last),(int16_t)(y+y0),(int16_t)(z+z0)};fwrite(row,2,4,out);}last=a;end=b;}
  }
  if(end>last){int16_t row[4]={(int16_t)last,(int16_t)(end-last),(int16_t)(y+y0),(int16_t)(z+z0)};fwrite(row,2,4,out);}
 }
 return fclose(out)!=0;
}
