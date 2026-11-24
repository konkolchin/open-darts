//*************************************************************************
//    Copyright (c) 2026
//    Delft University of Technology, the Netherlands
//
//    This file is part of the open Delft Advanced Research Terra Simulator
//    (open-DARTS). It is distributed under the Apache License.
//*************************************************************************

//--------------------------------------------------------------------------
#ifndef OPENDARTS_LINEAR_SOLVERS_LINSOLV_ROCDSS_HPP
#define OPENDARTS_LINEAR_SOLVERS_LINSOLV_ROCDSS_HPP
//--------------------------------------------------------------------------

#if defined(WITH_GPU) && defined(OD_HIP_GPU)

#include "csr_matrix.hpp"
#include "data_types.hpp"
#include "linear_solver_base.hpp"
#include "linsolv_iface_bos.hpp"
#include "scalar_csr_adapter.hpp"

#include <memory>
#include <vector>

namespace opendarts
{
  namespace linear_solvers
  {
    /** @brief Sparse direct solver on the AMD GPU via rocSOLVER CSRRF.

        Selected by ``sim_params.gpu_cudss`` (``CuDSSSolverSpec``). There is
        no ROCm build of NVIDIA cuDSS. CSRRF keeps the same three phases:
        one analysis, a numeric refactorization on each setup, and a solve
        per right-hand side. SuperLU produces the first L and U, because
        CSRRF refactorization needs an existing factorization of the same
        sparsity pattern. A later Jacobian that breaks those pivots is
        seeded from SuperLU again. */
    template <uint8_t N_BLOCK_SIZE>
    class linsolv_rocdss : public opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>,
                           public opendarts::linear_solvers::linear_solver_base
    {
    public:
      linsolv_rocdss();
      ~linsolv_rocdss();

      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::init;
      using opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::setup;

      int solve(opendarts::linear_solvers::csr_matrix_base * /*matrix*/,
          opendarts::config::mat_float *v,
          opendarts::config::mat_float *r) override
      {
        return solve(v, r);
      }

      int init(opendarts::linear_solvers::csr_matrix_base *A,
          opendarts::config::index_t max_iters,
          opendarts::config::mat_float tolerance) override;

      int setup(opendarts::linear_solvers::csr_matrix_base *A) override;

      int set_prec(opendarts::linear_solvers::linsolv_iface *prec_input) override;

      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input,
          int max_iters,
          double tolerance) override
      {
        return this->init(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input),
            static_cast<opendarts::config::index_t>(max_iters),
            static_cast<opendarts::config::mat_float>(tolerance));
      }

      int setup(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *A_input) override
      {
        return this->setup(static_cast<opendarts::linear_solvers::csr_matrix_base *>(A_input));
      }

      int solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X) override;

      int get_n_iters() override;

      opendarts::config::mat_float get_residual() override;

    private:
      int bind_host_scalar();
      int capture_sorted_pattern();
      int upload_matrix_values();
      int seed_factorization();
      void release_factor();

      void *handle_ = nullptr;
      void *rfinfo_ = nullptr;

      opendarts::linear_solvers::csr_matrix_base *A_matrix = nullptr;
      std::unique_ptr<opendarts::linear_solvers::scalar_csr_adapter> scalar_adapter_;
      opendarts::linear_solvers::csr_matrix<1> scalar_owned_;

      int n_ = 0;
      int nnz_a_ = 0;
      int nnz_t_ = 0;
      bool analyzed_ = false;
      // Scalar CSR with columns sorted inside each row. value_gather_[k] is
      // the source index of sorted entry k; it stays empty when the matrix
      // is already sorted.
      std::vector<int> host_row_ptr_;
      std::vector<int> host_col_ind_;
      std::vector<int> value_gather_;

      int *d_row_ptr_ = nullptr;
      int *d_col_ind_ = nullptr;
      double *d_values_ = nullptr;
      int *d_ptr_t_ = nullptr;
      int *d_ind_t_ = nullptr;
      double *d_val_t_ = nullptr;
      int *d_piv_p_ = nullptr;
      int *d_piv_q_ = nullptr;
      double *d_b_ = nullptr;
    };
  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU && OD_HIP_GPU

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_LINSOLV_ROCDSS_HPP
//--------------------------------------------------------------------------
