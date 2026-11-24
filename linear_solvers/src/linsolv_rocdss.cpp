//*************************************************************************
//    Copyright (c) 2026
//    Delft University of Technology, the Netherlands
//
//    This file is part of the open Delft Advanced Research Terra Simulator
//    (open-DARTS). It is distributed under the Apache License.
//*************************************************************************

#if defined(WITH_GPU) && defined(OD_HIP_GPU)

#include "linsolv_rocdss.hpp"

#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <slu_ddefs.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "block_csr_matrix.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    namespace
    {
      struct Csr
      {
        std::vector<int> ptr;
        std::vector<int> ind;
        std::vector<double> val;
      };

      bool hip_ok(hipError_t st, const char *where)
      {
        if (st == hipSuccess)
          return true;
        std::fprintf(stderr, "linsolv_rocdss: %s failed (%s)\n", where, hipGetErrorString(st));
        return false;
      }

      bool roc_ok(rocblas_status st, const char *where)
      {
        if (st == rocblas_status_success)
          return true;
        std::fprintf(stderr, "linsolv_rocdss: %s failed with status %d\n", where, static_cast<int>(st));
        return false;
      }

      // CSC (column pointers, row indices) to CSR with columns sorted in each row.
      Csr csc_to_csr(int n, const std::vector<int> &col_ptr, const std::vector<int> &row_ind,
          const std::vector<double> &values)
      {
        Csr csr;
        csr.ptr.assign(static_cast<std::size_t>(n) + 1, 0);
        const int nnz = col_ptr.empty() ? 0 : col_ptr.back();
        for (int k = 0; k < nnz; ++k)
          ++csr.ptr[static_cast<std::size_t>(row_ind[static_cast<std::size_t>(k)]) + 1];
        for (int i = 0; i < n; ++i)
          csr.ptr[static_cast<std::size_t>(i) + 1] += csr.ptr[static_cast<std::size_t>(i)];
        csr.ind.resize(static_cast<std::size_t>(nnz));
        csr.val.resize(static_cast<std::size_t>(nnz));
        std::vector<int> cursor = csr.ptr;
        for (int col = 0; col < n; ++col)
        {
          for (int k = col_ptr[static_cast<std::size_t>(col)]; k < col_ptr[static_cast<std::size_t>(col) + 1]; ++k)
          {
            const int row = row_ind[static_cast<std::size_t>(k)];
            const int dest = cursor[static_cast<std::size_t>(row)]++;
            csr.ind[static_cast<std::size_t>(dest)] = col;
            csr.val[static_cast<std::size_t>(dest)] = values[static_cast<std::size_t>(k)];
          }
        }
        for (int row = 0; row < n; ++row)
        {
          const int begin = csr.ptr[static_cast<std::size_t>(row)];
          const int end = csr.ptr[static_cast<std::size_t>(row) + 1];
          std::vector<std::pair<int, double>> entries;
          entries.reserve(static_cast<std::size_t>(end - begin));
          for (int k = begin; k < end; ++k)
            entries.emplace_back(csr.ind[static_cast<std::size_t>(k)], csr.val[static_cast<std::size_t>(k)]);
          std::sort(entries.begin(), entries.end(),
              [](const std::pair<int, double> &a, const std::pair<int, double> &b) { return a.first < b.first; });
          for (int k = begin; k < end; ++k)
          {
            csr.ind[static_cast<std::size_t>(k)] = entries[static_cast<std::size_t>(k - begin)].first;
            csr.val[static_cast<std::size_t>(k)] = entries[static_cast<std::size_t>(k - begin)].second;
          }
        }
        return csr;
      }

      // SuperLU stores the supernode triangle of U inside L and leaves the
      // unit diagonal of L implicit. The bundle CSRRF consumes wants L with
      // that diagonal present and last in each row, and U with its diagonal.
      bool superlu_factors_to_csr(SuperMatrix *L, SuperMatrix *U, Csr *l_csr, Csr *u_csr)
      {
        if (L == nullptr || U == nullptr || L->Store == nullptr || U->Store == nullptr)
          return false;
        auto *l_store = static_cast<SCformat *>(L->Store);
        auto *u_store = static_cast<NCformat *>(U->Store);
        const int n = static_cast<int>(L->ncol);
        const double *l_val = static_cast<const double *>(l_store->nzval);
        const double *u_val = static_cast<const double *>(u_store->nzval);

        std::vector<int> l_col_ptr(static_cast<std::size_t>(n) + 1, 0);
        std::vector<int> u_col_ptr(static_cast<std::size_t>(n) + 1, 0);
        std::vector<int> l_row_ind;
        std::vector<int> u_row_ind;
        std::vector<double> l_values;
        std::vector<double> u_values;
        l_row_ind.reserve(static_cast<std::size_t>(l_store->nnz) + static_cast<std::size_t>(n));
        l_values.reserve(l_row_ind.capacity());
        u_row_ind.reserve(static_cast<std::size_t>(u_store->nnz) + static_cast<std::size_t>(l_store->nnz));
        u_values.reserve(u_row_ind.capacity());

        for (int supernode = 0; supernode <= l_store->nsuper; ++supernode)
        {
          const int col_begin = l_store->sup_to_col[supernode];
          const int col_end = l_store->sup_to_col[supernode + 1];
          const int_t row_begin = l_store->rowind_colptr[col_begin];
          const int_t row_end = l_store->rowind_colptr[col_begin + 1];
          for (int col = col_begin; col < col_end; ++col)
          {
            for (int_t ptr = u_store->colptr[col]; ptr < u_store->colptr[col + 1]; ++ptr)
            {
              u_row_ind.push_back(static_cast<int>(u_store->rowind[ptr]));
              u_values.push_back(u_val[ptr]);
            }
            int_t val_at = l_store->nzval_colptr[col];
            int_t row_at = row_begin;
            for (; row_at < row_end; ++row_at, ++val_at)
            {
              if (l_store->rowind[row_at] > col)
                break;
              u_row_ind.push_back(static_cast<int>(l_store->rowind[row_at]));
              u_values.push_back(l_val[val_at]);
            }
            l_row_ind.push_back(col);
            l_values.push_back(1.0);
            for (; row_at < row_end; ++row_at, ++val_at)
            {
              l_row_ind.push_back(static_cast<int>(l_store->rowind[row_at]));
              l_values.push_back(l_val[val_at]);
            }
            l_col_ptr[static_cast<std::size_t>(col) + 1] = static_cast<int>(l_row_ind.size());
            u_col_ptr[static_cast<std::size_t>(col) + 1] = static_cast<int>(u_row_ind.size());
          }
        }
        *l_csr = csc_to_csr(n, l_col_ptr, l_row_ind, l_values);
        *u_csr = csc_to_csr(n, u_col_ptr, u_row_ind, u_values);
        return l_csr->ptr.back() >= n && u_csr->ptr.back() >= n;
      }

      template <typename T>
      T *device_copy(const std::vector<T> &host)
      {
        if (host.empty())
          return nullptr;
        T *device = nullptr;
        if (hipMalloc(&device, host.size() * sizeof(T)) != hipSuccess)
          return nullptr;
        if (hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess)
        {
          hipFree(device);
          return nullptr;
        }
        return device;
      }
    } // namespace

    template <uint8_t N_BLOCK_SIZE>
    linsolv_rocdss<N_BLOCK_SIZE>::linsolv_rocdss()
    {
      opendarts::linear_solvers::linsolv_iface_bos<N_BLOCK_SIZE>::solver = this;
    }

    template <uint8_t N_BLOCK_SIZE>
    void linsolv_rocdss<N_BLOCK_SIZE>::release_factor()
    {
      if (rfinfo_ != nullptr)
      {
        rocsolver_destroy_rfinfo(static_cast<rocsolver_rfinfo>(rfinfo_));
        rfinfo_ = nullptr;
      }
      hipFree(d_ptr_t_);
      hipFree(d_ind_t_);
      hipFree(d_val_t_);
      hipFree(d_piv_p_);
      hipFree(d_piv_q_);
      d_ptr_t_ = nullptr;
      d_ind_t_ = nullptr;
      d_val_t_ = nullptr;
      d_piv_p_ = nullptr;
      d_piv_q_ = nullptr;
      nnz_t_ = 0;
      analyzed_ = false;
    }

    template <uint8_t N_BLOCK_SIZE>
    linsolv_rocdss<N_BLOCK_SIZE>::~linsolv_rocdss()
    {
      release_factor();
      hipFree(d_row_ptr_);
      hipFree(d_col_ind_);
      hipFree(d_values_);
      hipFree(d_b_);
      if (handle_ != nullptr)
        rocblas_destroy_handle(static_cast<rocblas_handle>(handle_));
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::bind_host_scalar()
    {
      scalar_adapter_.reset();
      if (auto *block = dynamic_cast<opendarts::linear_solvers::block_csr_matrix *>(A_matrix))
      {
        scalar_adapter_ = std::make_unique<opendarts::linear_solvers::scalar_csr_adapter>(*block);
        n_ = static_cast<int>(scalar_adapter_->n_rows());
        nnz_a_ = static_cast<int>(scalar_adapter_->nnz());
        return n_ > 0 ? 0 : -1;
      }
      auto *typed = dynamic_cast<opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *>(A_matrix);
      if (typed == nullptr)
      {
        std::fprintf(stderr, "linsolv_rocdss: unsupported csr_matrix_base subclass\n");
        return -1;
      }
      if (N_BLOCK_SIZE == 1)
      {
        n_ = static_cast<int>(typed->n_rows);
        nnz_a_ = static_cast<int>(typed->n_non_zeros);
        return 0;
      }
      if (scalar_owned_.to_nb_1(typed) != 0)
        return -1;
      n_ = static_cast<int>(scalar_owned_.n_rows);
      nnz_a_ = static_cast<int>(scalar_owned_.n_non_zeros);
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::capture_sorted_pattern()
    {
      const int *row_ptr = nullptr;
      const int *col_ind = nullptr;
      if (scalar_adapter_)
      {
        row_ptr = scalar_adapter_->row_ptr();
        col_ind = scalar_adapter_->col_ind();
      }
      else if (N_BLOCK_SIZE == 1)
      {
        auto *typed = static_cast<opendarts::linear_solvers::csr_matrix<1> *>(A_matrix);
        row_ptr = typed->get_rows_ptr();
        col_ind = typed->get_cols_ind();
      }
      else
      {
        row_ptr = scalar_owned_.get_rows_ptr();
        col_ind = scalar_owned_.get_cols_ind();
      }
      host_row_ptr_.assign(row_ptr, row_ptr + n_ + 1);
      host_col_ind_.assign(col_ind, col_ind + nnz_a_);
      value_gather_.clear();
      bool sorted = true;
      for (int row = 0; row < n_; ++row)
      {
        for (int k = host_row_ptr_[static_cast<std::size_t>(row)] + 1;
             k < host_row_ptr_[static_cast<std::size_t>(row) + 1]; ++k)
        {
          if (host_col_ind_[static_cast<std::size_t>(k)]
              < host_col_ind_[static_cast<std::size_t>(k) - 1])
            sorted = false;
        }
      }
      if (sorted)
        return 0;
      value_gather_.resize(static_cast<std::size_t>(nnz_a_));
      std::vector<int> order(static_cast<std::size_t>(nnz_a_));
      for (int row = 0; row < n_; ++row)
      {
        const int begin = host_row_ptr_[static_cast<std::size_t>(row)];
        const int end = host_row_ptr_[static_cast<std::size_t>(row) + 1];
        for (int k = begin; k < end; ++k)
          order[static_cast<std::size_t>(k)] = k;
        std::sort(order.begin() + begin, order.begin() + end, [&](int a, int b) {
          return host_col_ind_[static_cast<std::size_t>(a)] < host_col_ind_[static_cast<std::size_t>(b)];
        });
      }
      std::vector<int> sorted_cols(static_cast<std::size_t>(nnz_a_));
      for (int k = 0; k < nnz_a_; ++k)
      {
        value_gather_[static_cast<std::size_t>(k)] = order[static_cast<std::size_t>(k)];
        sorted_cols[static_cast<std::size_t>(k)] = host_col_ind_[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
      }
      host_col_ind_.swap(sorted_cols);
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::upload_matrix_values()
    {
      const double *values = nullptr;
      if (scalar_adapter_)
      {
        scalar_adapter_->refresh();
        values = scalar_adapter_->values();
      }
      else if (N_BLOCK_SIZE == 1)
      {
        auto *typed = dynamic_cast<opendarts::linear_solvers::csr_matrix<1> *>(A_matrix);
        if (typed == nullptr)
          return -1;
        values = typed->get_values();
      }
      else
      {
        if (scalar_owned_.to_nb_1(
                dynamic_cast<opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *>(A_matrix))
            != 0)
          return -1;
        values = scalar_owned_.get_values();
      }
      if (value_gather_.empty())
      {
        return hip_ok(hipMemcpy(d_values_, values, static_cast<std::size_t>(nnz_a_) * sizeof(double),
                          hipMemcpyHostToDevice),
                   "copy Jacobian values")
                   ? 0
                   : -1;
      }
      std::vector<double> sorted(static_cast<std::size_t>(nnz_a_));
      for (int k = 0; k < nnz_a_; ++k)
        sorted[static_cast<std::size_t>(k)] = values[value_gather_[static_cast<std::size_t>(k)]];
      return hip_ok(hipMemcpy(d_values_, sorted.data(), static_cast<std::size_t>(nnz_a_) * sizeof(double),
                        hipMemcpyHostToDevice),
                 "copy Jacobian values")
                 ? 0
                 : -1;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::seed_factorization()
    {
      release_factor();
      if (upload_matrix_values() != 0)
        return -1;

      const double *values = nullptr;
      if (scalar_adapter_)
        values = scalar_adapter_->values();
      else if (N_BLOCK_SIZE == 1)
        values = static_cast<opendarts::linear_solvers::csr_matrix<1> *>(A_matrix)->get_values();
      else
        values = scalar_owned_.get_values();

      std::vector<double> slu_values(static_cast<std::size_t>(nnz_a_));
      if (value_gather_.empty())
        std::copy(values, values + nnz_a_, slu_values.begin());
      else
      {
        for (int k = 0; k < nnz_a_; ++k)
          slu_values[static_cast<std::size_t>(k)] = values[value_gather_[static_cast<std::size_t>(k)]];
      }
      std::vector<int> slu_cols = host_col_ind_;
      std::vector<int> slu_rows = host_row_ptr_;
      std::vector<double> rhs(static_cast<std::size_t>(n_), 0.0);
      std::vector<int> perm_r(static_cast<std::size_t>(n_));
      std::vector<int> perm_c(static_cast<std::size_t>(n_));

      superlu_options_t options;
      SuperLUStat_t stat;
      SuperMatrix a_super, b_super, l_super, u_super;
      int info = 0;
      set_default_options(&options);
      options.IterRefine = SLU_DOUBLE;
      options.ColPerm = COLAMD;
      StatInit(&stat);
      l_super.Store = nullptr;
      u_super.Store = nullptr;
      dCreate_CompCol_Matrix(&a_super, n_, n_, nnz_a_, slu_values.data(), slu_cols.data(), slu_rows.data(), SLU_NR,
          SLU_D, SLU_GE);
      dCreate_Dense_Matrix(&b_super, n_, 1, rhs.data(), n_, SLU_DN, SLU_D, SLU_GE);
      dgssv(&options, &a_super, perm_c.data(), perm_r.data(), &l_super, &u_super, &b_super, &stat, &info);

      Csr l_csr;
      Csr u_csr;
      const bool extracted = info == 0 && superlu_factors_to_csr(&l_super, &u_super, &l_csr, &u_csr);
      Destroy_SuperMatrix_Store(&a_super);
      Destroy_SuperMatrix_Store(&b_super);
      if (l_super.Store != nullptr)
        Destroy_SuperNode_Matrix(&l_super);
      if (u_super.Store != nullptr)
        Destroy_CompCol_Matrix(&u_super);
      StatFree(&stat);
      if (!extracted)
      {
        std::fprintf(stderr, "linsolv_rocdss: SuperLU seed failed (info %d)\n", info);
        return -1;
      }

      // CSRRF applies Bhat[i] = B[pivP[i]] and X[pivQ[i]] = Xhat[i], with
      // P*A*Q = L*U. SuperLU stores perm[old] = new for Pr*A*Pc = L*U.
      std::vector<int> piv_p(static_cast<std::size_t>(n_));
      std::vector<int> piv_q(static_cast<std::size_t>(n_));
      for (int old = 0; old < n_; ++old)
      {
        piv_p[static_cast<std::size_t>(perm_r[static_cast<std::size_t>(old)])] = old;
        piv_q[static_cast<std::size_t>(perm_c[static_cast<std::size_t>(old)])] = old;
      }

      const int nnz_l = l_csr.ptr.back();
      const int nnz_u = u_csr.ptr.back();
      nnz_t_ = nnz_l + nnz_u - n_;
      std::vector<int> ptr_t(static_cast<std::size_t>(n_) + 1, 0);
      std::vector<int> ind_t(static_cast<std::size_t>(nnz_t_), 0);
      std::vector<double> val_t(static_cast<std::size_t>(nnz_t_), 0.0);

      int *d_ptr_l = device_copy(l_csr.ptr);
      int *d_ind_l = device_copy(l_csr.ind);
      double *d_val_l = device_copy(l_csr.val);
      int *d_ptr_u = device_copy(u_csr.ptr);
      int *d_ind_u = device_copy(u_csr.ind);
      double *d_val_u = device_copy(u_csr.val);
      d_ptr_t_ = device_copy(ptr_t);
      d_ind_t_ = device_copy(ind_t);
      d_val_t_ = device_copy(val_t);
      d_piv_p_ = device_copy(piv_p);
      d_piv_q_ = device_copy(piv_q);
      const bool copied = d_ptr_l && d_ind_l && d_val_l && d_ptr_u && d_ind_u && d_val_u && d_ptr_t_ && d_ind_t_
                          && d_val_t_ && d_piv_p_ && d_piv_q_;
      if (!copied
          || !roc_ok(rocsolver_create_rfinfo(reinterpret_cast<rocsolver_rfinfo *>(&rfinfo_),
                        static_cast<rocblas_handle>(handle_)),
              "rocsolver_create_rfinfo")
          || !roc_ok(rocsolver_dcsrrf_sumlu(static_cast<rocblas_handle>(handle_), n_, nnz_l, d_ptr_l, d_ind_l, d_val_l,
                        nnz_u, d_ptr_u, d_ind_u, d_val_u, d_ptr_t_, d_ind_t_, d_val_t_),
              "rocsolver_dcsrrf_sumlu")
          || !roc_ok(rocsolver_dcsrrf_analysis(static_cast<rocblas_handle>(handle_), n_, 1, nnz_a_, d_row_ptr_,
                        d_col_ind_, d_values_, nnz_t_, d_ptr_t_, d_ind_t_, d_val_t_, d_piv_p_, d_piv_q_, d_b_, n_,
                        static_cast<rocsolver_rfinfo>(rfinfo_)),
              "rocsolver_dcsrrf_analysis"))
      {
        hipFree(d_ptr_l);
        hipFree(d_ind_l);
        hipFree(d_val_l);
        hipFree(d_ptr_u);
        hipFree(d_ind_u);
        hipFree(d_val_u);
        release_factor();
        return -1;
      }
      hipFree(d_ptr_l);
      hipFree(d_ind_l);
      hipFree(d_val_l);
      hipFree(d_ptr_u);
      hipFree(d_ind_u);
      hipFree(d_val_u);
      analyzed_ = true;
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::init(opendarts::linear_solvers::csr_matrix_base *A_input,
        opendarts::config::index_t /*max_iters*/, opendarts::config::mat_float /*tolerance*/)
    {
      A_matrix = A_input;
      release_factor();
      hipFree(d_row_ptr_);
      hipFree(d_col_ind_);
      hipFree(d_values_);
      hipFree(d_b_);
      d_row_ptr_ = nullptr;
      d_col_ind_ = nullptr;
      d_values_ = nullptr;
      d_b_ = nullptr;
      if (handle_ != nullptr)
      {
        rocblas_destroy_handle(static_cast<rocblas_handle>(handle_));
        handle_ = nullptr;
      }
      if (bind_host_scalar() != 0 || capture_sorted_pattern() != 0)
        return -1;
      if (!roc_ok(rocblas_create_handle(reinterpret_cast<rocblas_handle *>(&handle_)), "rocblas_create_handle"))
        return -1;

      std::vector<double> zeros(static_cast<std::size_t>(nnz_a_), 0.0);
      std::vector<double> bzeros(static_cast<std::size_t>(n_), 0.0);
      d_row_ptr_ = device_copy(host_row_ptr_);
      d_col_ind_ = device_copy(host_col_ind_);
      d_values_ = device_copy(zeros);
      d_b_ = device_copy(bzeros);
      if (d_row_ptr_ == nullptr || d_col_ind_ == nullptr || d_values_ == nullptr || d_b_ == nullptr)
        return -1;
      // The pattern is fixed here. Numeric values arrive at the first setup,
      // which is the first time the assembled Jacobian exists.
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::setup(opendarts::linear_solvers::csr_matrix_base *A_input)
    {
      if (this->timer_setup)
        this->timer_setup->node["ROCDSS"].start();
      A_matrix = A_input;
      int rc = 0;
      if (!analyzed_)
        rc = seed_factorization();
      else if (upload_matrix_values() != 0
               || !roc_ok(rocsolver_dcsrrf_refactlu(static_cast<rocblas_handle>(handle_), n_, nnz_a_, d_row_ptr_,
                             d_col_ind_, d_values_, nnz_t_, d_ptr_t_, d_ind_t_, d_val_t_, d_piv_p_, d_piv_q_,
                             static_cast<rocsolver_rfinfo>(rfinfo_)),
                   "rocsolver_dcsrrf_refactlu"))
      {
        std::fprintf(stderr, "linsolv_rocdss: refactorization failed; seeding again\n");
        rc = seed_factorization();
      }
      if (this->timer_setup)
        this->timer_setup->node["ROCDSS"].stop();
      return rc;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::solve(opendarts::config::mat_float *B, opendarts::config::mat_float *X)
    {
      if (this->timer_solve)
        this->timer_solve->node["ROCDSS"].start();
      int rc = 0;
      if (!analyzed_)
        rc = -1;
      if (rc == 0
          && !hip_ok(hipMemcpy(d_b_, B, static_cast<std::size_t>(n_) * sizeof(double), hipMemcpyHostToDevice),
              "copy RHS"))
        rc = -1;
      if (rc == 0
          && !roc_ok(rocsolver_dcsrrf_solve(static_cast<rocblas_handle>(handle_), n_, 1, nnz_t_, d_ptr_t_, d_ind_t_,
                        d_val_t_, d_piv_p_, d_piv_q_, d_b_, n_, static_cast<rocsolver_rfinfo>(rfinfo_)),
              "rocsolver_dcsrrf_solve"))
        rc = -1;
      if (rc == 0 && !hip_ok(hipDeviceSynchronize(), "synchronize solve"))
        rc = -1;
      if (rc == 0
          && !hip_ok(hipMemcpy(X, d_b_, static_cast<std::size_t>(n_) * sizeof(double), hipMemcpyDeviceToHost),
              "copy solution"))
        rc = -1;
      if (rc == 0)
      {
        for (int i = 0; i < n_; ++i)
        {
          if (!std::isfinite(X[i]))
          {
            rc = -1;
            break;
          }
        }
      }
      if (this->timer_solve)
        this->timer_solve->node["ROCDSS"].stop();
      return rc;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::get_n_iters()
    {
      return 1;
    }

    template <uint8_t N_BLOCK_SIZE>
    opendarts::config::mat_float linsolv_rocdss<N_BLOCK_SIZE>::get_residual()
    {
      return 0;
    }

    template <uint8_t N_BLOCK_SIZE>
    int linsolv_rocdss<N_BLOCK_SIZE>::set_prec(opendarts::linear_solvers::linsolv_iface * /*prec_input*/)
    {
      return 0;
    }

#include "linsolv_rocdss_instantiations.inc"

  } // namespace linear_solvers
} // namespace opendarts

#endif // WITH_GPU && OD_HIP_GPU
