// Modified from independent_scan.cpp (Apache 2.0, FatManLean): cutoff 21/250, supports 7 and up, completions also for grids with holes.
// Independent directional scan (own code). Gauges: translations fixed on the first two moving rows in
// ascending y, slopes fixed on the LAST two rows with >= 2 points. Exact arithmetic in Z[sqrt5].
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
typedef long long ll; typedef unsigned long long u64;
int NR; vector<array<int,5>> crow;
struct Prof { array<int,18> s; bool moving; vector<int> rows, limited; };
vector<Prof> prof; vector<array<int,5>> jobs;
vector<u64> PH;                                   // packed 5-bin histograms, index ((a*NR+b)*2+ii)*5+s
inline u64 ph(int a,int b,int ii,int s){ return PH[((size_t(a)*NR+b)*2+ii)*5+s]; }
const u64 M40 = (1ULL<<40)-1;
inline u64 rot(u64 v,int r){ return r ? (((v<<(8*r))|(v>>(8*(5-r))))&M40) : v; }  // bin j -> bin j+r
inline bool positive(ll a, ll b){
  if(a>=0&&b>=0) return a>0||b>0;
  if(a<=0&&b<=0) return false;
  __int128 A=(__int128)a*a, B5=(__int128)5*b*b; return a>0 ? A>B5 : B5>A; }
inline void sq(const int h[5], ll &a, ll &b){   // 2|sum h_j w^j|^2 = a + b sqrt5
  ll n0=0,n1=0,n2=0; for(int j=0;j<5;j++){ n0+=h[j]*h[j]; n1+=h[j]*h[(j+1)%5]; n2+=h[j]*h[(j+2)%5]; }
  a=2*n0-n1-n2; b=n1-n2; }
struct Pass { int job; int rep[5], m[5]; };
struct Stat { ll jobs=0, grids=0, tests=0, passes=0; };
int main(int argc,char**argv){
  ifstream f("data84.txt"); f>>NR; crow.resize(NR);
  for(auto&r:crow) for(int&v:r) f>>v;
  for(int p=0;p<55;p++){ Prof P; for(int&v:P.s) f>>v; int mv,n; f>>mv>>n; P.moving=mv; P.rows.resize(n); for(int&v:P.rows) f>>v;
    f>>n; P.limited.resize(n); for(int&v:P.limited) f>>v; prof.push_back(P); }
  int J; f>>J; jobs.resize(J); for(auto&j:jobs) for(int&v:j) f>>v; if(!f){ puts("read error"); return 1; }
  PH.assign(size_t(NR)*NR*10,0);
  for(int a=0;a<NR;a++) for(int b=0;b<NR;b++) for(int ii=0;ii<2;ii++) for(int s=0;s<5;s++){
    int i=ii+1, h[5]={0,0,0,0,0};
    for(int x=0;x<5;x++){ int A=crow[a][x],B=crow[a][(x+i)%5],C=crow[b][(x+s)%5],D=crow[b][(x+s+i)%5];
      if(A>=0&&B>=0&&C>=0&&D>=0) h[(A+D-B-C+10)%5]++; }
    u64 v=0; for(int j=0;j<5;j++) v|=u64(h[j])<<(8*j); PH[((size_t(a)*NR+b)*2+ii)*5+s]=v; }
  bool validate = argc>1 && string(argv[1])=="validate";
  mt19937_64 rng(12345);
  vector<Stat> st(26); vector<Pass> passes; ll holepass=0;
  long done=0;
  #pragma omp parallel for schedule(dynamic,4)
  for(int jb=0;jb<J;jb++){
    if(validate && jb%97) continue;
    auto &g=jobs[jb]; array<int,18> S{}; for(int y=0;y<5;y++) for(int q=0;q<18;q++) S[q]+=prof[g[y]].s[q];
    ll k=S[0], d=k*(k-1);
    ll A0=3000*k*k+250*d*d-252*k*k*k*k+125*((24*S[16]-d)*(24*S[16]-d)+(24*S[17]-d)*(24*S[17]-d)), B0=0;
    for(int q=0;q<3;q++){ int h[5]; for(int j=0;j<5;j++) h[j]=S[1+5*q+j]; ll a,b; sq(h,a,b); ll w=q==1?72000:36000; A0+=w*a; B0+=w*b; }
    if(k<7 || positive(A0,B0)){ printf("ineligible job %d\n",jb); exit(1); }
    // gauges
    bool tfix[5]={}, sfix[5]={}; int c=0;
    for(int y=0;y<5&&c<2;y++) if(prof[g[y]].moving){ tfix[y]=1; c++; }
    c=0; for(int y=4;y>=0&&c<2;y--) if(prof[g[y]].s[0]>=2){ sfix[y]=1; c++; }
    vector<pair<int,int>> opt[5]; ll grids=1, leaves=1;
    for(int y=0;y<5;y++){ auto &P=prof[g[y]]; auto &pool=(P.moving&&tfix[y])?P.limited:P.rows;
      int ns=(P.s[0]>=2&&!sfix[y])?5:1; grids*=pool.size();
      for(int r:pool) for(int m=0;m<ns;m++) opt[y].push_back({r,m}); leaves*=opt[y].size(); }
    ll npass=0; vector<Pass> mine;
    int rep[5], m[5];
    for(auto&o0:opt[0]){ rep[0]=o0.first; m[0]=o0.second;
    for(auto&o1:opt[1]){ rep[1]=o1.first; m[1]=o1.second;
    for(auto&o2:opt[2]){ rep[2]=o2.first; m[2]=o2.second;
    for(auto&o3:opt[3]){ rep[3]=o3.first; m[3]=o3.second;
    for(auto&o4:opt[4]){ rep[4]=o4.first; m[4]=o4.second;
      ll A=A0,B=B0; bool pass=true;
      for(int ii=0;ii<2&&pass;ii++) for(int t=1;t<=2&&pass;t++) for(int s=0;s<5;s++){
        u64 acc=0;
        for(int y=0;y<5;y++){ int y2=(y+t)%5; int r=(((ii+1)*(m[y2]-m[y]))%5+5)%5; acc+=rot(ph(rep[y],rep[y2],ii,s),r); }
        int h[5]; for(int j=0;j<5;j++) h[j]=(acc>>(8*j))&255;
        ll a,b; sq(h,a,b); A+=36000*a; B+=36000*b;
        if(!validate && positive(A,B)){ pass=false; break; }
      }
      if(validate){
        if(rng()%200000==0){
          #pragma omp critical
          { printf("V %.6f", (A + B*sqrt(5.0))/600.0);
            for(int y=0;y<5;y++) for(int x=0;x<5;x++){ int v=crow[rep[y]][x]; printf(" %d", v<0?-1:(v+m[y]*x)%5); }
            printf("\n"); }
        }
        continue;
      }
      if(pass){ npass++; Pass P; P.job=jb; for(int y=0;y<5;y++){P.rep[y]=rep[y];P.m[y]=m[y];} mine.push_back(P); }
    }}}}}
    #pragma omp critical
    { st[k].jobs++; st[k].grids+=grids; st[k].tests+=leaves; st[k].passes+=npass;
      if(k<25) holepass+=npass; passes.insert(passes.end(),mine.begin(),mine.end());
      if(++done%2000==0){ fprintf(stderr,"%ld jobs done\n",done); fflush(stderr); } }
  }
  if(validate) return 0;
  ll T=0,G=0,PS=0;
  for(int k=7;k<=25;k++){ printf("%d %lld %lld %lld %lld\n",k,st[k].jobs,st[k].grids,st[k].tests,st[k].passes); T+=st[k].tests; G+=st[k].grids; PS+=st[k].passes; }
  printf("TOTAL tests %lld  passes %lld  passes with holes %lld\n",T,PS,holepass);

  map<int,array<ll,3>> R; map<int,double> lowest; ll ex=0;
  for(auto&P:passes) for(int cc=0;cc<5;cc++) for(int e=0;e<5;e++){ ex++; int F[5][5],k=0;
    for(int y=0;y<5;y++) for(int x=0;x<5;x++){ int v=crow[P.rep[y]][x]; F[y][x]=v<0?-1:(v+P.m[y]*x+cc*y*y*y+e*y*y*y*y)%5; k+=v>=0; }
    ll A=0,B=0; // 2*k^4*P over ALL steps incl. zero
    for(int u=0;u<25;u++) for(int v=0;v<25;v++){ int h[5]={0,0,0,0,0};
      for(int y=0;y<5;y++) for(int x=0;x<5;x++){ int p=F[y][x],q=F[(y+u/5)%5][(x+u%5)%5],r=F[(y+v/5)%5][(x+v%5)%5],s=F[(y+u/5+v/5)%5][(x+u%5+v%5)%5]; if((p|q|r|s)>=0) h[(p+s-q-r+10)%5]++; }
      ll a,b; sq(h,a,b); A+=a; B+=b; }
    double Pv=(A+B*sqrt(5.0))/2/pow(k,4); if(!lowest.count(k)||Pv<lowest[k]) lowest[k]=Pv;
    ll k4=(ll)k*k*k*k; R[k][0]++;
    if(!positive(250*A-42*k4,250*B)){ R[k][1]++; if(B==0 && 625*A==98*k4) R[k][2]++; } }
  printf("completions %lld\n",ex);
  for(auto&z:R) printf("k=%d completions %lld at/below 0.084: %lld, of which exactly 49/625: %lld, lowest P seen %.9f\n",z.first,z.second[0],z.second[1],z.second[2],lowest[z.first]);
}
