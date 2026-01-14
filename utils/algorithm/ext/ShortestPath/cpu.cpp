#include <torch/types.h>
#include <torch/extension.h>
#include <vector>
#include <cstdio>
#include <cmath>

namespace ShortestPath {
using Tensor_t = torch::Tensor;

// template< typename scalar_t >
// inline scalar_t pow2(scalart_t x)
// {
//     return pow(x, 2);
// }

template < typename scalar_t, typename index_t >
void floyd_cpu_impl(
    torch::TensorAccessor<scalar_t, 2 > cost, // b, Nq, d
    torch::TensorAccessor<index_t,  2 > path  // b, Nq
)
{
    const size_t Nv = cost.size(0);

    for(size_t k=0; k<Nv; ++k){
    printf("[%ld/%ld]\n", k, Nv);

    for(size_t i=0; i<Nv; ++i){
        for(size_t j=0; j<Nv; ++j){

            scalar_t temp = cost[i][k] + cost[j][k];
            if ( temp < cost[i][j] ){
                cost[i][j] = temp;
                path[i][j] = k;
            }

        }
    }
    }

}


// using Tensor_t      = torch::Tensor;

Tensor_t floyd_cpu(
    Tensor_t cost
)
{
    const size_t nv = cost.size(0);

    auto path = torch::full({nv, nv}, -1, cost.options().dtype(torch::kInt32));

    AT_DISPATCH_FLOATING_TYPES(cost.scalar_type(), "floyd", [&]{
        floyd_cpu_impl<scalar_t, int32_t>(
            cost.accessor< scalar_t, 2 >(),
            path.accessor< int32_t,  2 >()
        );

    });

    return path;
}

}
