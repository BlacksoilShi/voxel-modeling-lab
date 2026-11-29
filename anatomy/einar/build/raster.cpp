// Conservative projected triangle footprint followed by plane/cell depth bounds.
// The dominant projection limits the depth span to at most three cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>
struct Corner { float p[3], color[3]; };
struct Cell { int16_t grid[3]; uint8_t color[3]; int8_t normal[3]; };
static_assert(sizeof(Cell)==12);
struct Hit { Cell cell; float distance; uint32_t face; float w1,w2; };
int main(int argc,char** argv) {
 if(argc<2 || argc>3)return 2;
 FILE* mapping=argc==3?std::fopen(argv[2],"wb"):nullptr;
 if(argc==3 && !mapping)return 3;
 uint32_t face=0;
 const float pitch=std::atof(argv[1]);
 if(!(pitch>0))return 2;
 Corner t[3]; std::unordered_map<uint64_t,Hit> cells;
 while(std::fread(t,sizeof(t),1,stdin)==1){
  uint32_t current=face++;
  float u[3],v[3],n[3];
  for(auto &c:t)for(float &x:c.p)x/=pitch;
  for(int j=0;j<3;j++){u[j]=t[1].p[j]-t[0].p[j];v[j]=t[2].p[j]-t[0].p[j];}
  for(int j=0;j<3;j++){int a=(j+1)%3,b=(j+2)%3;n[j]=u[a]*v[b]-u[b]*v[a];}
  int d=0; for(int j=1;j<3;j++)if(std::abs(n[j])>std::abs(n[d]))d=j;
  if(std::abs(n[d])<1e-8f)continue;
  int a=(d+1)%3,b=(d+2)%3;
  float length=std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
  float slopeA=n[a]/n[d],slopeB=n[b]/n[d],span=(std::abs(slopeA)+std::abs(slopeB))*.5f;
  int g[3];
  auto bounds=[&](int k){return std::array<int,2>{int(std::floor(std::min({t[0].p[k],t[1].p[k],t[2].p[k]}))),int(std::floor(std::max({t[0].p[k],t[1].p[k],t[2].p[k]})))};};
  auto ba=bounds(a),bb=bounds(b),bd=bounds(d);
  for(g[a]=ba[0];g[a]<=ba[1];++g[a])for(g[b]=bb[0];g[b]<=bb[1];++g[b]){
   float x=g[a]+.5f-t[0].p[a],y=g[b]+.5f-t[0].p[b];
   float w1=(x*v[b]-y*v[a])/n[d],w2=(u[a]*y-u[b]*x)/n[d],w0=1-w1-w2;
   float tol=.5f/std::abs(n[d]);
   if(w1 < -tol*(std::abs(v[b])+std::abs(v[a])) || w2 < -tol*(std::abs(u[b])+std::abs(u[a])) ||
     w0 < -tol*(std::abs(v[b]-u[b])+std::abs(v[a]-u[a])))continue;
   float z=t[0].p[d]-slopeA*x-slopeB*y;
   int lo=std::max(bd[0],int(std::floor(z-span))),hi=std::min(bd[1],int(std::floor(z+span)));
   w0=std::max(w0,0.f);w1=std::max(w1,0.f);w2=std::max(w2,0.f);float total=w0+w1+w2;
   for(g[d]=lo;g[d]<=hi;g[d]++){
    float distance=std::abs((g[d]+.5f-z)*n[d])/length;
    uint64_t key=(uint64_t(uint16_t(g[2]))<<32)|(uint64_t(uint16_t(g[1]))<<16)|uint16_t(g[0]);
    auto it=cells.find(key);if(it!=cells.end()&&it->second.distance<=distance)continue;
    Hit h{}; h.distance=distance;h.face=current;h.w1=w1/total;h.w2=w2/total;
    for(int j=0;j<3;j++){
     h.cell.grid[j]=g[j];h.cell.normal[j]=std::lround(n[j]/length*127);
     h.cell.color[j]=std::clamp(std::lround((w0*t[0].color[j]+w1*t[1].color[j]+w2*t[2].color[j])/total),0l,255l);
    }cells[key]=h;
   }
  }
 }
 std::vector<uint64_t> keys;for(auto &kv:cells)keys.push_back(kv.first);std::sort(keys.begin(),keys.end());
 for(auto key:keys){
  const auto& hit=cells[key];
  if(std::fwrite(&hit.cell,sizeof(Cell),1,stdout)!=1)return 3;
  if(mapping){std::fwrite(&hit.face,4,1,mapping);std::fwrite(&hit.w1,4,1,mapping);std::fwrite(&hit.w2,4,1,mapping);}
 }
 if(mapping && std::fclose(mapping))return 3;
}
