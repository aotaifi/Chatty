// CPU branching kernel for walker_gradient_check.py, no external dependencies.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

extern "C" void gfmc_evolve(std::int64_t *states, std::int64_t *labels,
                            const double *cdf, const double *branch,
                            int nstates, int nwalkers, int steps,
                            std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0,1.0);
    std::vector<std::int64_t> proposed(nwalkers), output(nwalkers), ancestry(nwalkers);
    std::vector<double> weight(nwalkers);
    for (int step=0; step<steps; ++step) {
        double total=0;
        for (int i=0; i<nwalkers; ++i) {
            const auto row=states[i];
            const double *start=cdf+row*nstates;
            const double u=uniform(rng);
            proposed[i]=std::lower_bound(start,start+nstates,u)-start;
            weight[i]=branch[row];
            total+=weight[i];
        }
        const double spacing=total/nwalkers, offset=uniform(rng)*spacing;
        int j=0;
        double cumulative=weight[0];
        for (int i=0; i<nwalkers; ++i) {
            const double target=offset+i*spacing;
            while (target>cumulative && j<nwalkers-1) cumulative+=weight[++j];
            output[i]=proposed[j];
            ancestry[i]=labels[j];
        }
        std::copy(output.begin(),output.end(),states);
        std::copy(ancestry.begin(),ancestry.end(),labels);
    }
}

// Rectangular spin basis and full rectangular space-group/spin-flip orbits.
// Caller provides choose(N,N/2) entries and a 2^N lookup array.
extern "C" int rectangular_orbits(int lx, int ly, std::uint32_t *states,
                                  std::int32_t *lookup, std::int32_t *orbit,
                                  std::int32_t *representatives,
                                  std::int32_t *sizes) {
    const int n=lx*ly;
    const std::uint32_t limit=1u<<n, mask=limit-1;
    std::fill(lookup,lookup+limit,-1);
    int count=0;
    for (std::uint32_t s=(1u<<(n/2))-1; s<limit; ) {
        states[count]=s;lookup[s]=count;orbit[count]=-1;++count;
        const auto c=s&-s, r=s+c;
        s=(((r^s)>>2)/c)|r;
    }
    int norbit=0;
    for (int k=0;k<count;++k) {
        if (orbit[k]>=0) continue;
        representatives[norbit]=k;sizes[norbit]=0;
        for (int sx: {-1,1}) for (int sy: {-1,1})
        for (int dx=0;dx<lx;++dx) for (int dy=0;dy<ly;++dy) {
            std::uint32_t z=0;
            for (int i=0;i<n;++i) {
                const int x=(sx*(i%lx)+dx+lx)%lx;
                const int y=(sy*(i/lx)+dy+ly)%ly;
                if ((states[k]>>i)&1u) z|=1u<<(x+lx*y);
            }
            for (auto v: {z,z^mask}) {
                const int row=lookup[v];
                if (orbit[row]<0) {orbit[row]=norbit;++sizes[norbit];}
            }
        }
        ++norbit;
    }
    return norbit;
}
