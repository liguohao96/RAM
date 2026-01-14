#include <torch/types.h>
#include <torch/extension.h>
#include <vector>
#include <cstdio>
#include <cmath>

#include "common.h"

namespace KNN {

// template< typename scalar_t >
// inline scalar_t pow2(scalart_t x)
// {
//     return pow(x, 2);
// }

template < typename scalar_t, typename index_t >
void bf_nns_cpu_impl(
    const torch::TensorAccessor< scalar_t, 3 > query,         // b, Nq, d
    const torch::TensorAccessor< scalar_t, 3 > target,        // b, Nt, d
    const torch::TensorAccessor< index_t,  1 > query_lengths, // b
    const torch::TensorAccessor< index_t,  1 > target_lengths, // b
          torch::TensorAccessor< index_t,  2 > result         // b, Nq
)
{
    const size_t BS = query.size(0);
    const size_t Nd = query.size(2);
    // const size_t NQ = query.size(1);
    // const size_t NT = query.size(0);

    for(size_t bi=0; bi<BS; ++bi)
    {
        index_t  nq       = query_lengths[bi];
        index_t  nt       = target_lengths[bi];
        for(index_t i=0; i<nq; ++i)
        {
            scalar_t min_dist = std::numeric_limits<scalar_t>::infinity();
            index_t  min_indx = static_cast<index_t>(-1);

            for(index_t j=0; j<nt; ++j)
            {
                scalar_t dist = static_cast<scalar_t>(0);
                for(size_t di=0; di<Nd; ++di)
                    dist += pow(query[bi][i][di] - target[bi][j][di], 2);
                
                if (dist < min_dist)
                {
                    min_dist = dist;
                    min_indx = j;
                }
            }

            if (min_indx >= 0)
                result[bi][i] = min_indx;
        }
    }
}


// using Tensor_t      = torch::Tensor;

torch::Tensor bf_nns_cpu(
    torch::Tensor query_v,
    torch::Tensor target_v,
    torch::Tensor query_length,
    torch::Tensor target_length
)
{
    const int batch_size = query_v.size(0);
    const int query_len  = query_v.size(1);
    const int target_len = target_v.size(1);
    const int dimension  = query_v.size(2);

    TORCH_CHECK(query_length.options().dtype()==target_length.options().dtype(), "length type mismatch");
    
    auto result = torch::full({batch_size, query_len}, -1, query_v.options().dtype(target_length.options().dtype()));

    AT_DISPATCH_FLOATING_TYPES(query_v.scalar_type(), "icp1", [&]{
        // using index_t = decltype(ScalartType2CPPType<target_length.scalar_type()>());
        // compute_distance_cpu_impl<scalar_t, index_t>(
        //     query_v.accessor <scalar_t, 3, RestrictPtr_t>(),
        //     target_v.accessor<scalar_t, 3, RestrictPtr_t>(),
        //     query_length.accessor <index_t, 1, RestrictPtr_t>(),
        //     target_length.accessor<index_t, 1, RestrictPtr_t>(),
        //     result.accessor<index_t, 2, RestrictPtr_t>()
        // );

        switch(target_length.scalar_type())
        {
            case at::ScalarType::Int:
            {
                using index_t = int32_t;

                bf_nns_cpu_impl<scalar_t, index_t>(
                    query_v.accessor      < scalar_t, 3 >(),
                    target_v.accessor     < scalar_t, 3 >(),
                    query_length.accessor < index_t,  1 >(),
                    target_length.accessor< index_t,  1 >(),
                    result.accessor       < index_t,  2 >()
                );
                break;
            }
            case at::ScalarType::Long:
            {
                using index_t = int64_t;

                bf_nns_cpu_impl<scalar_t, index_t>(
                    query_v.accessor      < scalar_t, 3 >(),
                    target_v.accessor     < scalar_t, 3 >(),
                    query_length.accessor < index_t,  1 >(),
                    target_length.accessor< index_t,  1 >(),
                    result.accessor       < index_t,  2 >()
                );
                break;
            }
            default:
                TORCH_CHECK(0, "unsupported type");
        }

    });

    return result;
}

}
