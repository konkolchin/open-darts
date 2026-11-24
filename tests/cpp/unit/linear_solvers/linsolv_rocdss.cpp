#include <iostream>

#if defined(OD_HIP_GPU)

#include "gpu_solver_check.hpp"
#include "linsolv_rocdss.hpp"

template <uint8_t N_BLOCK_SIZE>
int test_rocdss()
{
  constexpr opendarts::config::index_t n_rows = 12;
  opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> A;
  if (od_gpu_test::make_block_tridiagonal(A, n_rows) != 0)
    return 1;

  const std::vector<opendarts::config::mat_float> rhs(static_cast<std::size_t>(n_rows) * N_BLOCK_SIZE, 1.0);
  std::vector<opendarts::config::mat_float> reference;
  if (od_gpu_test::superlu_reference(A, rhs, reference) != 0)
    return 1;

  opendarts::linear_solvers::linsolv_rocdss<N_BLOCK_SIZE> solver;
  ::timer_node timer_setup;
  ::timer_node timer_solve;
  solver.init_timer_nodes(&timer_setup, &timer_solve);
  std::vector<opendarts::config::mat_float> solution(rhs.size(), 0.0);
  // The second setup takes the refactor path. Both solves use host pointers.
  if (solver.init(&A, 1, 0.0) != 0 || solver.setup(&A) != 0 || solver.setup(&A) != 0
      || solver.solve(const_cast<opendarts::config::mat_float *>(rhs.data()), solution.data()) != 0)
    return 1;

  const opendarts::config::mat_float error_max = od_gpu_test::max_abs_diff(solution, reference);
  return od_gpu_test::report("rocSOLVER CSRRF", N_BLOCK_SIZE, error_max, true);
}

int main()
{
  int error_output = 0;
  error_output += test_rocdss<1>();
  error_output += test_rocdss<2>();
  return error_output;
}

#else

int main()
{
  std::cout << "SKIP linsolv_rocdss: this build is not the AMD GPU build" << std::endl;
  return 0;
}

#endif
