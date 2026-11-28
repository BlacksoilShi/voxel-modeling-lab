#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
using Row=std::array<int16_t,4>;
std::vector<Row> read(FILE* in){
 std::vector<Row> rows;Row r;
 while(fread(r.data(),sizeof(r),1,in)==1)rows.push_back(r);
 return rows;
}
int key(const Row& r){return (int(r[3])+12000)*24000+(int(r[2])+12000);}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 FILE* a=fopen(argv[1],"rb"),*b=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");
 if(!a||!b||!out)return 3;
 auto tissue=read(a),cut=read(b);size_t j=0;
 for(auto row:tissue){
  int line=key(row),x=row[0],end=x+row[1];
  while(j<cut.size()&&(key(cut[j])<line||(key(cut[j])==line&&cut[j][0]+cut[j][1]<=x)))j++;
  for(size_t k=j;k<cut.size()&&key(cut[k])==line&&cut[k][0]<end;k++){
   int a=cut[k][0],b=a+cut[k][1];
   if(a>x){row[0]=x;row[1]=std::min(a,end)-x;fwrite(row.data(),sizeof(row),1,out);}
   x=std::max(x,b);if(x>=end)break;
  }
  if(x<end){row[0]=x;row[1]=end-x;fwrite(row.data(),sizeof(row),1,out);}
 }
 fclose(a);fclose(b);return fclose(out)!=0;
}
