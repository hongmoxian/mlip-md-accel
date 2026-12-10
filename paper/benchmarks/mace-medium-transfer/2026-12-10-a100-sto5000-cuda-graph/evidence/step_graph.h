#pragma once
#include <cuda_runtime.h>
#include <functional>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <string>

inline void checked_graph(cudaError_t err, const char* label) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("CUDA Graph ")+label+": "+cudaGetErrorString(err));
}

struct StepCallbacks {
  std::function<void()> clear, integrate;
  bool advanced = false;
};
extern thread_local StepCallbacks sto_step;
extern thread_local bool sto_capturing;

struct PairGraph {
  cudaGraphExec_t exec = nullptr;
  std::vector<const void*> pointers;
  std::uint64_t generation = 0;
  double dt = 0;
  int captures=0, replays=0, builds=0, advanced=0;
  bool nve=false;
  void discard() {
    if (exec) checked_graph(cudaGraphExecDestroy(exec),"destroy");
    exec=nullptr;
  }
  ~PairGraph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (captures || builds)
      std::fprintf(stderr,"GRAPH_STATS captures=%d replays=%d topology_builds=%d integrated=%d\n",captures,replays,builds,advanced);
  }
};
