#include "../new_roads/phast.cpp"
// Simple distance-only CH. Three counts, ranks, then CSR for each direction.
extern "C" size_t serialize(const ContractionHierarchy*ch,U*out){
 size_t pos=3;
 if(out){out[0]=ch->rank.size();out[1]=ch->forward.head.size();out[2]=ch->backward.head.size();}
 auto write=[&](const vector<U>&v){if(out)copy(v.begin(),v.end(),out+pos);pos+=v.size();};
 write(ch->rank);
 for(auto *a:{&ch->forward,&ch->backward}){write(a->first_out);write(a->head);write(a->weight);}
 return pos;
}
extern "C" ContractionHierarchy* restore(const U*in){
 auto *ch=new ContractionHierarchy;
 size_t pos=3;U n=in[0];
 auto read=[&](vector<U>&v,U len){v.assign(in+pos,in+pos+len);pos+=len;};
 read(ch->rank,n);
 int i=1;
 for(auto *a:{&ch->forward,&ch->backward}){
    U m=in[i++];read(a->first_out,n+1);read(a->head,m);read(a->weight,m);
 }
 return ch;
}
