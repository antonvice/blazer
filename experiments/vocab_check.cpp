// Compare every GGUF piece and its re-tokenization with both special-token policies.
#include "llama.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    auto params=llama_model_default_params(); params.vocab_only=true;
    auto begin=std::chrono::steady_clock::now();
    auto *m=llama_model_load_from_file(argv[1],params);
    if (!m) return 1;
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    const auto *v=llama_model_get_vocab(m);
    uint64_t hash=14695981039346656037ULL; uint64_t total=0;
    auto add=[&](uint32_t n){
        for (int i=0;i<4;++i){hash^=(n>>(8*i))&255;hash*=1099511628211ULL;}
    };
    std::vector<char> piece(128);
    std::vector<llama_token> ids(1024);
    for(int id=0;id<llama_vocab_n_tokens(v);++id){
        int len=llama_token_to_piece(v,id,piece.data(),int(piece.size()),0,true);
        if(len<0){piece.resize(-len);len=llama_token_to_piece(v,id,piece.data(),int(piece.size()),0,true);}
        if(len<0)return 1;
        add(id); add(len);
        for(int k=0;k<len;k++) add(static_cast<unsigned char>(piece[k]));
        for(bool special : {false,true}){
            int n=llama_tokenize(v,piece.data(),len,ids.data(),int(ids.size()),false,special);
            if(n<0){ids.resize(-n);n=llama_tokenize(v,piece.data(),len,ids.data(),int(ids.size()),false,special);}
            if(n<0)return 1;
            add(n); total+=n;
            for(int k=0;k<n;++k) add(ids[k]);
        }
    }
    std::printf("{\"vocab\":%d,\"ids\":%llu,\"hash\":\"%016llx\",\"load_s\":%.6f}\n",
        llama_vocab_n_tokens(v),(unsigned long long)total,(unsigned long long)hash,seconds);
    llama_model_free(m);
}
