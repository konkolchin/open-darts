//--------------------------------------------------------------------------
#ifndef OPENDARTS_TESTS_GPU_SOLVER_CHECK_HPP
#define OPENDARTS_TESTS_GPU_SOLVER_CHECK_HPP
//--------------------------------------------------------------------------

// Block-tridiagonal system shared by the GPU BiCGStab, GMRES, and block-ILU
// tests. Diagonal blocks keep the host row-major layout identical to the
// column-major layout of the device block-CSR product. A block-tridiagonal
// pattern has no fill beyond itself, so ILU(0) is the exact factorization
// and the Krylov solves must match the SuperLU reference.

#include <cmath>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

#include "csr_matrix.hpp"
#include "linsolv_superlu.hpp"
#include "timer_node.h"

namespace od_gpu_test
{
  inline void fill_diag(opendarts::config::mat_float *block, int n, opendarts::config::mat_float diag)
  {
    for (int i = 0; i < n * n; ++i)
      block[i] = 0.0;
    for (int i = 0; i < n; ++i)
      block[i * n + i] = diag;
  }

  template <uint8_t N_BLOCK_SIZE>
  int make_block_tridiagonal(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &A,
      opendarts::config::index_t n_rows)
  {
    const opendarts::config::index_t n_non_zeros = 3 * n_rows - 2;
    if (A.init(n_rows, n_rows, n_non_zeros) != 0)
      return 1;

    opendarts::config::index_t *rows_ptr = A.get_rows_ptr();
    opendarts::config::index_t *cols_ind = A.get_cols_ind();
    opendarts::config::mat_float *values = A.get_values();
    opendarts::config::index_t block = 0;
    rows_ptr[0] = 0;
    for (opendarts::config::index_t row = 0; row < n_rows; ++row)
    {
      if (row > 0)
      {
        cols_ind[block] = row - 1;
        fill_diag(values + block * N_BLOCK_SIZE * N_BLOCK_SIZE, N_BLOCK_SIZE, -1.0);
        ++block;
      }
      cols_ind[block] = row;
      fill_diag(values + block * N_BLOCK_SIZE * N_BLOCK_SIZE, N_BLOCK_SIZE, 4.0);
      ++block;
      if (row + 1 < n_rows)
      {
        cols_ind[block] = row + 1;
        fill_diag(values + block * N_BLOCK_SIZE * N_BLOCK_SIZE, N_BLOCK_SIZE, -1.0);
        ++block;
      }
      rows_ptr[row + 1] = block;
    }
    return block == n_non_zeros ? 0 : 1;
  }

  template <uint8_t N_BLOCK_SIZE>
  int superlu_reference(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &A,
      const std::vector<opendarts::config::mat_float> &rhs,
      std::vector<opendarts::config::mat_float> &solution)
  {
    opendarts::linear_solvers::linsolv_superlu<N_BLOCK_SIZE> solver;
    ::timer_node timer_setup;
    ::timer_node timer_solve;
    solver.init_timer_nodes(&timer_setup, &timer_solve);
    solution.assign(rhs.size(), 0.0);
    if (solver.init(&A, 0, 0.0) != 0 || solver.setup(&A) != 0)
      return 1;
    return solver.solve(const_cast<opendarts::config::mat_float *>(rhs.data()), solution.data());
  }

  template <uint8_t N_BLOCK_SIZE>
  int upload(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &A)
  {
    if (A.init_device(static_cast<int>(A.n_rows), static_cast<int>(A.n_non_zeros)) != 0)
      return 1;
    if (A.copy_struct_to_device() != 0 || A.copy_values_to_device() != 0)
      return 1;
    return 0;
  }

  inline int device_rhs(const std::vector<opendarts::config::mat_float> &rhs, double *&rhs_d, double *&sol_d)
  {
    const std::size_t bytes = rhs.size() * sizeof(double);
    if (cudaMalloc(&rhs_d, bytes) != cudaSuccess || cudaMalloc(&sol_d, bytes) != cudaSuccess)
      return 1;
    if (cudaMemcpy(rhs_d, rhs.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
      return 1;
    if (cudaMemset(sol_d, 0, bytes) != cudaSuccess)
      return 1;
    return 0;
  }

  inline opendarts::config::mat_float max_abs_diff(const std::vector<opendarts::config::mat_float> &got,
      const std::vector<opendarts::config::mat_float> &reference)
  {
    opendarts::config::mat_float worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
    {
      const opendarts::config::mat_float diff = std::abs(got[i] - reference[i]);
      if (diff > worst)
        worst = diff;
    }
    return worst;
  }

  inline int report(const char *solver, int block_size, opendarts::config::mat_float error_max, bool ok)
  {
    std::cout << solver << " block size " << block_size << ":" << std::endl;
    std::cout << "   Error max :" << error_max << std::endl;
    if (!ok || !(error_max <= 1e-12))
    {
      std::cout << "   FAIL" << std::endl;
      return 1;
    }
    std::cout << "   OK" << std::endl;
    return 0;
  }
} // namespace od_gpu_test

//--------------------------------------------------------------------------
#endif // OPENDARTS_TESTS_GPU_SOLVER_CHECK_HPP
//--------------------------------------------------------------------------
