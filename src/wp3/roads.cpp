#include <routingkit/osm_decoder.h>
#include <routingkit/osm_profile.h>
#include <unordered_map>
#include <vector>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cassert>
using namespace std;using namespace RoutingKit;
using U=uint32_t;using L=uint64_t;using Dir=OSMWayDirectionCategory;
struct Node{double lat,lon;};
struct Edge{U u,v,t;};
int main(int argc,char**argv){
 vector<Node> coords;unordered_map<L,U> id;vector<Edge>edges;
 id.reserve(3000000);
 unordered_read_osm_pbf(argv[1],nullptr,[&](L i,const vector<L>&way,const TagMap&tags){
    auto is_ferry=[&](const char* key){auto s=tags[key];return s && string(s)=="ferry";};
    if(is_ferry("route")||is_ferry("highway")||(tags["ferry"]&&string(tags["ferry"])=="yes"))return;
    if(!is_osm_way_used_by_cars(i,tags))return;
    auto d=get_osm_car_direction_category(i,tags);if(d==Dir::closed)return;
    U speed=get_osm_way_speed(i,tags);if(!speed)return;
    U prev=~0u;
    for(auto v:way){
       auto j=id.emplace(v,id.size()).first->second;
       if(prev!=~0u&&prev!=j){
          if(d!=Dir::only_open_backwards)edges.push_back({prev,j,speed});
          if(d!=Dir::only_open_forwards)edges.push_back({j,prev,speed});
       }
       prev=j;
    }
 },nullptr);
 coords.resize(id.size(),{999.,999.});
 unordered_read_osm_pbf(argv[1],[&](L i,double lat,double lon,const TagMap&){
    auto it=id.find(i);if(it!=id.end())coords[it->second]={lat,lon};
 },nullptr,nullptr);
 cerr<<id.size()<<" points, "<<edges.size()<<" raw arcs\n";
 for(auto &e:edges){
    const auto &a=coords[e.u],&b=coords[e.v];assert(a.lat<90&&b.lat<90);
    constexpr double rad=M_PI/180.;
    double x=sin((a.lat-b.lat)*rad*.5),y=sin((a.lon-b.lon)*rad*.5);
    double m=12742000.*asin(sqrt(x*x+cos(a.lat*rad)*cos(b.lat*rad)*y*y));
    e.t=max(1L,lround(m*3600/e.t));
 }
 sort(edges.begin(),edges.end(),[](Edge a,Edge b){return a.u!=b.u?a.u<b.u:a.v!=b.v?a.v<b.v:a.t<b.t;});
 edges.erase(unique(edges.begin(),edges.end(),[](Edge a,Edge b){return a.u==b.u&&a.v==b.v;}),edges.end());
 U n=id.size(),m=edges.size();ofstream f(argv[2],ios::binary);
 f.write((char*)&n,4);f.write((char*)&m,4);f.write((char*)edges.data(),m*12);
 f.write((char*)coords.data(),n*16);assert(f.good());
}
