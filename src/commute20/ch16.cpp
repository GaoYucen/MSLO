#include <routingkit/contraction_hierarchy.h>
#include <sys/resource.h>
#include <fstream>
#include <chrono>
#include <iostream>
using namespace std;
int main(int argc,char**argv){
 auto t=chrono::steady_clock::now();
 ifstream f(argv[1],ios::binary);
 unsigned n,m;f.read((char*)&n,4).read((char*)&m,4);if(!f)return 1;
 vector<unsigned>a(m),b(m),c(m);
 for(unsigned i=0;i<m;i++)f.read((char*)&a[i],4).read((char*)&b[i],4).read((char*)&c[i],4);
 if(!f)return 2;
 auto h=RoutingKit::ContractionHierarchy::build(n,move(a),move(b),move(c));
 h.save_file(argv[2]);rusage r;getrusage(RUSAGE_SELF,&r);
 cout.precision(12);cout<<chrono::duration<double>(chrono::steady_clock::now()-t).count()<<" "<<r.ru_maxrss<<endl;
}
