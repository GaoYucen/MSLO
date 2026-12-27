    assert(argc==7 && num_q==100000);
    ofstream truth(argv[6],ios::binary);
    truth.write(reinterpret_cast<const char*>(gt.data()),num_q*4);
    truth.close(); assert(truth.good());
    ifstream mi(argv[5],ios::binary|ios::ate);assert(mi.good());
    vector<B> ms(size_t(mi.tellg()));mi.seekg(0);mi.read((char*)ms.data(),ms.size());assert(mi.good());
    vector<double> y(num_q),ref(num_q);
    upper17(ms.data(),pairs.data(),num_q,nullptr,nullptr,ref.data());
    vector<int> order={0,1,2};mt19937_64 rng(81700);
    vector<double> hlc_us,hhl_us,mslo_us;
    auto run=[&](int method){
        auto start=chrono::steady_clock::now();
        if(method==0)hlc.query_batch(pairs.data(),num_q,out_hlc.data());
        if(method==1)upper17(ms.data(),pairs.data(),num_q,nullptr,nullptr,y.data());
        if(method==2)hhl_query_batch(off[0],off1,raw_hubs,pairs.data(),num_q,out_hhl.data());
        double dt=chrono::duration<double>(chrono::steady_clock::now()-start).count()*1e6/num_q;
        if(method==0)assert(out_hlc==gt);
        if(method==1)assert(y==ref);
        if(method==2)assert(out_hhl==gt);
        return dt;
    };
    for(int r=0;r<6;++r){
        shuffle(order.begin(),order.end(),rng);
        for(int m:order){
            double v=run(m);
            printf("ROUND %d %d %.10f\n",r,m,v);
            if(r)(m==0?hlc_us:m==1?mslo_us:hhl_us).push_back(v);
        }
    }
    ofstream pred(string(argv[6])+".mslo",ios::binary);
    pred.write((const char*)ref.data(),num_q*8);pred.close();assert(pred.good());
