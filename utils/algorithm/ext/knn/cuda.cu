#include <torch/types.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#define THRESHOLD 8
#define WARPSIZE  32
namespace KNN {

template <typename scalar_t, typename index_t>
__global__ void compute_distance_v3(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ target,
    const index_t* __restrict__ query_length,
    const index_t* __restrict__ target_length,
          index_t* __restrict__ result,
    int batch_size,
    int q_len, int t_len,
    const int d
)
{
    // __shared__ memory
    extern __shared__ __align__(sizeof(scalar_t)) unsigned char my_smem[];

    size_t num_scalar_t = d + blockDim.x;
    size_t pad_to_align = num_scalar_t*sizeof(scalar_t) % sizeof(index_t);

    scalar_t *q_point  = reinterpret_cast<scalar_t *>(my_smem); // d
    scalar_t *min_dist = reinterpret_cast<scalar_t *>(my_smem+d*sizeof(scalar_t)); // blockDim.x
    index_t  *min_ind  = reinterpret_cast<index_t  *>(my_smem+num_scalar_t*sizeof(scalar_t)+pad_to_align); // blockDim.x

    // thread index
    const size_t i  = blockIdx.x;
    const size_t ti = threadIdx.x;
    const size_t bn = i / (q_len);
    const size_t qn = i % (q_len);

    // length
    const index_t q_length = query_length[bn];
    const index_t t_length = target_length[bn];

    // printf("ignore qn=%d, q_length=%d, t_length=%d\n", qn, q_length, t_length);

    // copy one query vector into __shared__ mem
    if (qn < q_length) 
        for(int di=ti; di<d; di+=blockDim.x)
            q_point[di] = query[bn*q_len*d + qn*d + di];

    min_dist[ti] = std::numeric_limits<scalar_t>::infinity() ;
    min_ind[ti]  = -1;
    __syncthreads();
    scalar_t diff, dist;
    
    // in each thread, find minimal distance in target
    if (qn < q_length) 
        for(index_t j = ti; j < t_length; j+=blockDim.x)  // start at ti, read blockDim.x target vector per iter
        {
            dist = static_cast<scalar_t>(0);
            for(int di=0; di<d; ++di)
            {
                diff = q_point[di] - target[bn*t_len*d + j*d + di];
                dist += diff * diff;
            }

            if(dist < min_dist[ti])                   // if smaller than local mimimal, record it
            {
                min_ind[ti]  = j;
                min_dist[ti] = dist;
            }
        }
    __syncthreads();
    
    // join thread minimal into final minimal by serial reduce
    if (qn < q_length) 
        if(ti == 0)
        {
            scalar_t _min_dist = std::numeric_limits<scalar_t>::infinity() ;
            index_t  _min_ind  = -1;
            for(size_t j=0; j<blockDim.x; ++j)
                if(min_ind[j]>=0 && min_dist[j]<_min_dist) // compare local minimal with global minimal
                {
                    _min_ind  = min_ind[j];
                    _min_dist = min_dist[j];
                }

            assert (_min_ind < t_length);
            if(_min_ind >= 0 && _min_ind < t_length)
                result[bn*q_len + qn] = _min_ind;
        }
}

template <typename scalar_t, typename index_t>
__global__ void compute_distance_v4(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ target,
    const index_t* __restrict__ query_length,
    const index_t* __restrict__ target_length,
          index_t* __restrict__ result,
    int batch_size,
    int q_len, int t_len,
    const int d
)
{
    // __shared__ memory
    extern __shared__ __align__(sizeof(scalar_t)) unsigned char my_smem[];

    size_t num_scalar_t = d + blockDim.x;
    size_t pad_to_align = num_scalar_t*sizeof(scalar_t) % sizeof(index_t);

    scalar_t *q_point  = reinterpret_cast<scalar_t *>(my_smem); // d
    scalar_t *min_dist = reinterpret_cast<scalar_t *>(my_smem+d*sizeof(scalar_t)); // blockDim.x
    index_t  *min_ind  = reinterpret_cast<index_t  *>(my_smem+num_scalar_t*sizeof(scalar_t)+pad_to_align); // blockDim.x

    // thread index
    const size_t i  = blockIdx.x;
    const size_t ti = threadIdx.x;
    const size_t bn = i / (q_len);
    const size_t qn = i % (q_len);
    
    // length
    const index_t q_length = query_length[bn];
    if (qn >= q_length) // quit if current query point is padded
        return;

    const index_t t_length = target_length[bn];

    // copy one query vector into __shared__ mem
    for(int di=ti; di<d; di+=blockDim.x)
        q_point[di] = query[bn*q_len*d + qn*d + di];

    __syncthreads();

    min_dist[ti] = std::numeric_limits<scalar_t>::infinity() ;
    min_ind[ti]  = -1;
    scalar_t diff, dist;
    
    // in each thread, find minimal distance in target
    for(index_t j = ti; j < t_length; j+=blockDim.x)  // start at ti, read blockDim.x target vector per iter
    {
        dist = static_cast<scalar_t>(0);
        for(int di=0; di<d; ++di)
        {
            diff = q_point[di] - target[bn*t_len*d + j*d + di];
            dist += diff * diff;
        }

        if(dist < min_dist[ti])                   // if smaller than local mimimal, record it
        {
            min_ind[ti]  = j;
            min_dist[ti] = dist;
        }
    }
    
    // join thread minimal into final minimal by parallel reduce

    uint32_t stride, end;
    size_t   another_tid;

    end    = blockDim.x;
    stride = end >> 1;

    while ( stride > 0 ){
        if ( end > WARPSIZE )
            __syncthreads();
        if ( ti*2 < end ){
            // active thread
            // compare and set
            another_tid = end - ti - 1;
            if ( min_ind[another_tid] >=0 && min_dist[another_tid] < min_dist[ti] ){
                min_dist[ti] = min_dist[another_tid];
                min_ind[ti]  = min_ind[ another_tid];
            }
        }

        // when `end` is odd
        // middle thread data won't change

        end    = end - stride;
        stride = end >> 1;
    }

    /*
    for exampe: reduce 5 thread in parallel
    loop 0: end=5, stride=2
        t0 = reduce(t0, t4)
        t1 = reduce(t1, t3)
        t2 = t2
        end    <= 3 = (5-2)
        stride <= 1 = (3>>1)
    loop 1: end=3, stride=1
        t0 = reduce(t0, t2)
        t1 = t1
        end    <= 2 = (3-1)
        stride <= 1 = (2>>1)
    loop 2: end=2, stride=1
        t0 = reduce(t0, t1)
        end    <= 1 = (2-1)
        stride <= 0 = (1>>1)
    loop 3: exit
    */

    if (ti == 0)
        if (min_ind[0] >= 0 && min_ind[0] < t_length)
            result[bn*q_len + qn] = min_ind[0];
}


using Tensor_t = torch::Tensor;
Tensor_t bf_nns_cuda(
    Tensor_t query_v,
    Tensor_t target_v,
    Tensor_t query_length,
    Tensor_t target_length
){
    const int batch_size = query_v.size(0);
    const int query_len  = query_v.size(1);
    const int target_len = target_v.size(1);
    const int dimension  = query_v.size(2);

    TORCH_CHECK(query_length.options().dtype()==target_length.options().dtype(), "length type mismatch");
    
    auto result = torch::full({batch_size, query_len}, -1, query_v.options().dtype(target_length.options().dtype()));
    
    dim3 threads = 512; 
    dim3 blocks  = batch_size*query_len;

    AT_DISPATCH_FLOATING_TYPES(query_v.scalar_type(), "icp1", [&]{
        switch(target_length.scalar_type())
        {

            case at::ScalarType::Int:
            {
                using index_t = int32_t;

                size_t num_scalar_t = dimension + threads.x;
                size_t pad_to_align = (num_scalar_t*sizeof(scalar_t)) % sizeof(index_t);

                // printf("index_t is int32_t, sizeof(index_t)=%d, pad=%d\n", sizeof(index_t), pad_to_align);

                compute_distance_v4<scalar_t, index_t><<<blocks, threads, num_scalar_t*sizeof(scalar_t) + pad_to_align + threads.x*sizeof(index_t)>>>(
                    query_v.data_ptr<scalar_t>(),
                    target_v.data_ptr<scalar_t>(),
                    query_length.data_ptr<index_t>(),
                    target_length.data_ptr<index_t>(),
                    result.data_ptr<index_t>(),
                    batch_size,
                    query_len, target_len,
                    dimension);
                break;
            }
            case at::ScalarType::Long:
            {
                using index_t = int64_t;

                size_t num_scalar_t = dimension + threads.x;
                size_t pad_to_align = (num_scalar_t*sizeof(scalar_t)) % sizeof(index_t);

                // printf("index_t is int64_t, sizeof(index_t)=%d, pad=%d\n", sizeof(index_t), pad_to_align);

                compute_distance_v4<scalar_t, index_t><<<blocks, threads, num_scalar_t*sizeof(scalar_t) + pad_to_align + threads.x*sizeof(index_t)>>>(
                    query_v.data_ptr<scalar_t>(),
                    target_v.data_ptr<scalar_t>(),
                    query_length.data_ptr<index_t>(),
                    target_length.data_ptr<index_t>(),
                    result.data_ptr<index_t>(),
                    batch_size,
                    query_len, target_len,
                    dimension);
                break;
            }
            default:
                TORCH_CHECK(0, "unsupported type");
        }


    });
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("Error in backward_rasterize_cuda_kernel_1: %s\n", cudaGetErrorString(err));
    
    return result;
}

// end of namespace
}