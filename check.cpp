#include<bits/stdc++.h>
using namespace std;
using I=long long;
const I S=1000000;
struct Row{int minimal,size,f[5];};
struct Group{int n,t[3][5],a,b; vector<Row> rows;};
Group G[80];
I cost(int *t){
 I v[3]={};
 for(int j=0;j<3;j++)for(int i=0;i<5;i++)v[j]+=t[i]*t[(i+j)%5];
 return (2*v[0]-v[1]-v[2])*S+2236068*(v[1]-v[2])-abs(v[1]-v[2]);
}
struct Job{
 int g[5],k=0; I budget,grids=0,tests=0,passed=0;
 vector<array<int,5>> slopes;
 int H[5][2][5]; // horizontal differences
 void run(){
  int t[3][5]={}; I a=0,b=0;
  vector<int> free;
  for(int i=0;i<5;i++){
   auto &h=G[g[i]];
   k+=h.n; a+=h.a;b+=h.b;
   if(h.n>=2)free.push_back(i);
   for(int j=0;j<3;j++)for(int l=0;l<5;l++)t[j][l]+=h.t[j][l];
  }
  int d=k*(k-1);
  budget=(12*S*(50LL*k*k*k*k/625-k*k-24*(a*a+b*b)+2*d*(a+b))+12*S*(50LL*k*k*k*k%625)/625-2*S*d*d)/144;
  for(int j=0;j<3;j++)budget-=(1+(j==1))*cost(t[j]);
  assert(budget>=0);
  int n=1;for(int j=2;j<(int)free.size();j++)n*=5;
  for(int j=0;j<n;j++){
   array<int,5> p={};int h=j;
   for(int l=2;l<(int)free.size();l++){p[free[l]]=h%5;h/=5;}
   slopes.push_back(p);
  }
  dfs(0,0);
 }
 void dfs(int y,int gauges){
  if(y==5){test();return;}
  for(auto&r:G[g[y]].rows){
   if(gauges<2&&!r.minimal)continue;
   for(int i=0;i<2;i++)for(int x=0;x<5;x++){
    int a=r.f[x],b=r.f[(x+i+1)%5];H[y][i][x]=a<0||b<0?-1:(5+b-a)%5;
   }
   dfs(y+1,gauges+(r.size==5));
  }
 }
 void test(){
  grids++; tests+=slopes.size();
  for(auto &p:slopes){
   I E=0;
   for(int j=0;j<2;j++)for(int t=1;t<=2;t++)for(int s=0;s<5;s++){
    int z[5]={};
    for(int i=0;i<5;i++){
      int h=(i+t)%5,o=15+(j+1)*(p[h]-p[i]);
      for(int x=0;x<5;x++){
       int a=H[i][j][x],b=H[h][j][(x+s)%5];
       if(a>=0&&b>=0)z[(o+b-a)%5]++;
      }
    }
    E+=max(0LL,cost(z));
    if(E>budget)goto next;
   }
   passed++;
   next:;
  }
 }
};
int main(){
 ifstream f("groups");int n; f>>n;
 for(int i=0;i<n;i++){
  auto &g=G[i];f>>g.n;for(auto &t:g.t)for(auto &a:t)f>>a;
  int m;f>>g.a>>g.b>>m;g.rows.resize(m);
  for(auto&r:g.rows){f>>r.minimal>>r.size;for(int &a:r.f)f>>a;}
 }
 assert(f);
 ifstream h("combined");vector<Job> v; Job j;
 while(h>>j.g[0]){for(int i=1;i<5;i++)h>>j.g[i]; assert(h);v.push_back(j);}
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<(int)v.size();i++)v[i].run();
 for(int k=9;k<=25;k++){
  I count=0,grids=0,tests=0,p=0;
  for(auto &j:v)if(j.k==k){count++;grids+=j.grids;tests+=j.tests;p+=j.passed;}
  cout<<k<<" "<<count<<" "<<grids<<" "<<tests<<" "<<p<<endl;
 }
}
