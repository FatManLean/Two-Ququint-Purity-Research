#include<bits/stdc++.h> // Modified from ../all.cpp: cutoff 21/250, supports 7 to 25, completions also for grids with holes
using namespace std;
using Row=array<int,5>;
using Sig=array<int,18>;
using L=long long;
struct Quad{ // a + b sqrt(5)
 L a=0,b=0;
 bool positive()const{
   if(a>=0&&b>=0)return a||b;
   if(a<=0&&b<=0)return false;
   __int128 delta=(__int128)a*a-5*(__int128)b*b;
   return (a>0?delta:-delta)>0;
 }
 void add(const Row &c,int weight){
  // twice the squared modulus
  for(int i=0;i<5;i++){
   a+=weight*c[i]*(2*c[i]-c[(i+1)%5]-c[(i+2)%5]);
   b+=weight*c[i]*(c[(i+1)%5]-c[(i+2)%5]);
  }
 }
};
Sig profile(Row p){
 Sig s={};
 for(int x=0;x<5;x++)if(p[x]>=0){
  s[0]++;
  for(int i=1;i<=2;i++){
   int a=p[(x+i)%5];if(a<0)continue;
   s[15+i]++;
   for(int j=i;j<=2;j++){
    int b=p[(x+j)%5],c=p[(x+i+j)%5];
    if(b>=0&&c>=0)s[1+5*(i+j-2)+(p[x]+c-a-b+10)%5]++;
   }
  }
 }
 return s;
}
Row affine(Row p,int a,int b){
 for(int i=0;i<5;i++)if(p[i]>=0)p[i]=(p[i]+a*i+b)%5;
 return p;
}
Row shift(Row p,int s){
 rotate(p.begin(),p.begin()+s,p.end());return p;
}
Row canon(Row p){
 Row t=p;
 for(int i=0;i<25;i++)t=min(t,affine(p,i/5,i%5));
 return t;
}
vector<Sig> label;
vector<vector<Row>> allrows,limited;
vector<vector<int>> action;
set<Row> jobs;
int covered=0;
Quad initial(Row g){
 Sig t={};
 for(int i:g)for(int j=0;j<18;j++)t[j]+=label[i][j];
 L k=t[0],d=k*(k-1);
 // 3000 times the deviation before transverse correlations, cutoff 21/250
 Quad v;
 v.a=2*(1500*k*k-126*k*k*k*k+125*d*d);
 for(int i:{16,17})v.a+=125*(24*t[i]-d)*(24*t[i]-d);
 for(int i=0;i<3;i++){
  Row r;copy_n(t.begin()+1+5*i,5,r.begin());
  v.add(r,i==1?72000:36000);
 }
 return v;
}
void enumerate(Row g={},int n=0,int low=0){
 if(n<5){for(int i=low;i<(int)label.size();i++){g[n]=i;enumerate(g,n+1,i);}return;}
 int k=0;for(int i:g)k+=label[i][0];
 if(k<7||k>25||initial(g).positive())return;
 for(auto &m:action){
  Row r;for(int i=0;i<5;i++)r[i]=m[g[i]];
  sort(r.begin(),r.end());if(r<g)return;
 }
 do{
  Row p=g;
  for(int a=1;a<5;a++)for(int b=0;b<5;b++){
    Row q;for(int i=0;i<5;i++)q[i]=g[(a*i+b)%5];
    p=min(p,q);
  }
  if(p==g){assert(jobs.count(p));covered++;}
 }while(next_permutation(g.begin(),g.end()));
}
struct Test{
 Row g;Quad base;
 vector<Row> options[5]; Row z[5];
 L total=0,passes=0,holes=0,equal=0;
 void finish(){
  passes++;
  L k=0;for(int i:g)k+=label[i][0];
  holes+=k<25;
  for(int c=0;c<5;c++)for(int e=0;e<5;e++){
    Row rows[5];
    for(int i=0;i<5;i++)rows[i]=affine(z[i],0,c*i*i*i+e*i*i*i*i);
    // 250 times (2 k^4 P) minus 42 k^4, over all pairs of steps
    Quad val{-42*k*k*k*k,0};
    for(int u=0;u<25;u++)for(int v=0;v<25;v++){
     Row cnt={};
     for(int y=0;y<5;y++)for(int x=0;x<5;x++){
       int a=rows[y][x],b=rows[(y+u/5)%5][(x+u)%5],d=rows[(y+v/5)%5][(x+v)%5];
       int f=rows[(y+u/5+v/5)%5][(x+u+v)%5];
       if((a|b|d|f)>=0)cnt[(10+a+f-b-d)%5]++;
     }
     val.add(cnt,250);
     if(val.positive())goto rejected;
    }
    // Every completion at or below the cutoff must be full support at exactly 49/625
    assert(k==25&&val.b==0&&val.a==500*49*625-42*k*k*k*k);
    // Recover the unique reduced polynomial and check its degree.
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)if(i+j>3){
     int sum=0;
     for(int y=0;y<5;y++)for(int x=0;x<5;x++){
       // coefficient of X^i Y^j in the Lagrange basis (1-(X-x)^4)(1-(Y-y)^4)
       auto L=[](int i,int a){
        if(i==0)return int(a==0);
        int t=-1;for(int b=i;b<4;b++)t*=a;
        return t;
       };
       sum+=rows[y][x]*L(i,x)*L(j,y);
     }
     assert(sum%5==0);
    }
    equal++;
    rejected:;
  }
 }
 void visit(int y){
  if(y>=0){for(auto &p:options[y]){z[y]=p;visit(y-1);}return;}
  total++; Quad q=base;
  for(int u:{2,1})for(int t:{2,1})for(int s=4;s>=0;s--){
   Row c={};
   for(int i=0;i<5;i++){
     auto &a=z[i],&b=z[(i+t)%5];
     for(int x=0;x<5;x++){
       int A=a[x],B=a[(x+u)%5],C=b[(x+s)%5],D=b[(x+s+u)%5];
       if((A|B|C|D)>=0)c[(A+D-B-C+10)%5]++;
     }
   }
   q.add(c,36000);
   if(q.positive())return;
  }
  finish();
 }
 L run(Row p){
  g=p;base=initial(g);int sl=0,tr=0;
  for(int i=4;i>=0;i--){
    int h=g[i],n=label[h][0];
    bool moving=limited[h].size()!=allrows[h].size();
    auto &pool=(moving&&tr<2)?limited[h]:allrows[h];
    int times=n>=2&&sl>=2?5:1;
    for(auto &r:pool)for(int m=0;m<times;m++)options[i].push_back(affine(r,m,0));
    tr+=moving;sl+=(n>=2);
  }
  visit(4);return total;
 }
};
int main(){
 ifstream f("groups");int n;f>>n;assert(n==55);
 map<Sig,int> dict;
 set<Row> seen;
 for(int i=0;i<n;i++){
  Sig s;for(int &x:s)f>>x;label.push_back(s);dict[s]=i;
  int count;f>>count;
  vector<Row> full,part;
  int orbit=0;
  for(int j=0;j<count;j++){
   int a,b;f>>a>>b;
   Row r;for(int &x:r)f>>x;
   assert(profile(r)==s&&canon(r)==r&&seen.insert(r).second);
   set<Row> images;
   for(int t=0;t<5;t++)images.insert(canon(shift(r,t)));
   assert(*images.begin()==r?a==1:a==0);
   assert(b==(int)images.size());if(j)assert(orbit==b);orbit=b;
   full.push_back(r);if(r==*images.rbegin())part.push_back(r);
  }
  allrows.push_back(full);limited.push_back(part);
 }
 assert(dict.size()==55&&f);
 for(int i=0;i<7776;i++){
  Row r;int h=i;for(auto &x:r){x=h%6-1;h/=6;}
  assert(seen.count(canon(r)));
 }
 for(int a=1;a<5;a++)for(int b=0;b<5;b++)for(int e:{1,4}){
  vector<int> m;
  for(auto &R:allrows){
   set<int> dest;
   for(auto &r:R)for(int c=0;c<5;c++){
    Row p;for(int i=0;i<5;i++){int t=r[(a*i+c)%5];p[i]=t<0?-1:(e*t+b*i*i)%5;}
    dest.insert(dict.at(profile(p)));
   }
   assert(dest.size()==1);m.push_back(*dest.begin());
  }
  action.push_back(m);
 }
 ifstream in("combined84");Row p;
 while(in>>p[0]){for(int i=1;i<5;i++)in>>p[i];assert(in);jobs.insert(p);}
 enumerate();
 cout<<"Exact profile coverage "<<covered<<" supplied "<<jobs.size()<<endl;
 vector<Row> list(jobs.begin(),jobs.end());
 L total=0,passes=0,holes=0,equal=0;
 #pragma omp parallel for reduction(+:total,passes,holes,equal) schedule(dynamic)
 for(int i=0;i<(int)list.size();i++){Test t;total+=t.run(list[i]);passes+=t.passes;holes+=t.holes;equal+=t.equal;}
 cout<<"Directional passes "<<passes<<" with holes "<<holes<<" equality checks "<<equal<<endl;cout<<"PASS "<<total<<" directional tests"<<endl;
}
