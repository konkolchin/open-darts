#include <iostream>

#if defined(WITH_GPU)

#include "gpu_solver_check.hpp"
#include "linsolv_cusparse_ilu.hpp"
#include "linsolv_gmres_gpu.hpp"

template <uint8_t N_BLOCK_SIZE>
int test_gmres()
{
  constexpr opendarts::config::index_t n_rows = 12;
  opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> A;
  if (od_gpu_test::make_block_tridiagonal(A, n_rows) != 0)
    return 1;

  const std::vector<opendarts::config::mat_float> rhs(static_cast<std::size_t>(n_rows) * N_BLOCK_SIZE, 1.0);
  std::vector<opendarts::config::mat_float> reference;
  if (od_gpu_test::superlu_reference(A, rhs, reference) != 0)
    return 1;
  if (od_gpu_test::upload(A) != 0)
    return 1;

  double *rhs_d = nullptr;
  double *sol_d = nullptr;
  if (od_gpu_test::device_rhs(rhs, rhs_d, sol_d) != 0)
    return 1;

  opendarts::linear_solvers::linsolv_gmres_gpu<N_BLOCK_SIZE> solver;
  ::timer_node timer_setup;
  ::timer_node timer_solve;
  solver.init_timer_nodes(&timer_setup, &timer_solve);
  solver.set_restart(20);
  solver.set_prec(new opendarts::linear_solvers::linsolv_cusparse_ilu<N_BLOCK_SIZE>());
  if (solver.init(&A, 50, 1e-14) != 0 || solver.setup(&A) != 0 || solver.solve(rhs_d, sol_d) != 0)
    return 1;

  cudaDeviceSynchronize();
  std::vector<opendarts::config::mat_float> solution(rhs.size(), 0.0);
  cudaMemcpy(solution.data(), sol_d, rhs.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaFree(rhs_d);
  cudaFree(sol_d);

  const opendarts::config::mat_float error_max = od_gpu_test::max_abs_diff(solution, reference);
  return od_gpu_test::report("GMRES", N_BLOCK_SIZE, error_max, solver.last_converged);
}

int main()
{
  int error_output = 0;
  error_output += test_gmres<1>();
  error_output += test_gmres<2>();
  return error_output;
}

#else

int main()
{
  std::cout << "SKIP linsolv_gmres_gpu: this build has no GPU" << std::endl;
  return 0;
}

#endif
