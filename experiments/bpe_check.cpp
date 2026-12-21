#include "../engine/bpe_ranks.h"
#include <cassert>
#include <map>

int main() {
    lab_bpe_ranks index;
    assert(index.find("unused", "unused") == -1 && index.merges().empty());
    std::vector<std::string> source{"a b", "a b", "", " ", "🌊 海", "a ", " x y", "malformed"};
    for (int i=0; i<8192; ++i)
        source.push_back("prefix"+std::to_string(i%97)+" suffix"+std::to_string(i%61));
    source.push_back("a b");
    for (size_t count : {source.size(), size_t(4), size_t(0)}) {
        std::map<std::pair<std::string,std::string>,int> oracle;
        for (size_t i=0;i<count;++i) {
            const auto & w = source[i];
            const auto sep = w.find(' ',1);
            const std::string a = sep==w.npos ? "" : w.substr(0,sep);
            const std::string b = sep==w.npos ? "" : w.substr(sep+1);
            oracle.emplace(std::make_pair(a,b),i);
        }
        index.load(count,[&](size_t i){return source[i].c_str();});
        std::vector<std::string> export_expected;
        for (const auto & entry : oracle) {
            auto id=entry.second;
            assert(index.find(entry.first.first,entry.first.second)==id);
            if (export_expected.size()<=size_t(id)) export_expected.resize(id+1);
            export_expected[id]=entry.first.first+" "+entry.first.second;
        }
        assert(index.size()==oracle.size() && index.merges()==export_expected);
        assert(index.find("absent","absent")==-1);
    }
}
