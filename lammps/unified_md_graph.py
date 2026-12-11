"""Restricted fixed-cell NVE replay, including force clear and Verlet kernels.

The captured segment ends with final_integrate(t) and initial_integrate(t+1).
Only the global pair-observables sampler may run between these operations.
Output steps and run boundaries use the ordinary integration order.
"""

from build_unified import once


INTERFACE = r'''
#pragma once
#include <functional>
#include <cstdint>
struct UnifiedMDStep {
  std::function<void()> clear, integrate;
  bool advanced=false, replayed=false, captured=false;
};
extern thread_local UnifiedMDStep unified_md_step;
'''


def pair_source(source):
    source = '#include "unified_md_step.h"\nthread_local UnifiedMDStep unified_md_step;\n' + source
    source = once(source, '  std::uint64_t generation=0, captures=0, replays=0, builds=0;',
                  '  std::uint64_t generation=0, captures=0, replays=0, builds=0, integrated=0;\n'
                  '  double dt=0;\n  bool md=false;')
    source = once(source, 'topology_builds=%llu\\n",', 'topology_builds=%llu integrated=%llu\\n",')
    source = once(source, '(unsigned long long)captures,(unsigned long long)replays,(unsigned long long)builds);',
                  '(unsigned long long)captures,(unsigned long long)replays,(unsigned long long)builds,\n'
                  '      (unsigned long long)integrated);')
    source = once(source, '  const bool graph_eligible=graph_requested && eflag_global && vflag_global &&\n'
                  '      !eflag_atom && !vflag_atom && !rebuild_topology;',
                  '  static const bool md_requested=unified_option("MLIP_MD_GRAPH");\n'
                  '  const bool md=bool(unified_md_step.integrate);\n'
                  '  const bool graph_eligible=graph_requested && eflag_global && vflag_global &&\n'
                  '      !eflag_atom && !vflag_atom && !rebuild_topology && (!md_requested || md);')
    source = once(source, '      mace->node_forces.data(),mace->node_energies.data()};',
                  '      mace->node_forces.data(),mace->node_energies.data(),\n'
                  '      atomKK->k_v.view<DeviceType>().data(),atomKK->k_mass.view<DeviceType>().data(),\n'
                  '      atomKK->k_mask.view<DeviceType>().data(),atomKK->k_rmass.view<DeviceType>().data()};')
    source = once(source, '    if (graph_state->generation!=execution_graph_generation || graph_state->pointers!=pointers)',
                  '    if (graph_state->generation!=execution_graph_generation || graph_state->pointers!=pointers\n'
                  '        || graph_state->dt!=update->dt || graph_state->md!=md)')
    source = once(source, '    graph_state->generation=execution_graph_generation;',
                  '    graph_state->generation=execution_graph_generation;\n'
                  '    graph_state->dt=update->dt;\n    graph_state->md=md;')
    source = once(source, '      ++graph_state->replays;',
                  '      ++graph_state->replays;\n'
                  '      unified_md_step.replayed=true;\n'
                  '      if (md) {unified_md_step.advanced=true; ++graph_state->integrated;}')
    source = once(source, '  const char* edge_kernel_label = rebuild_topology',
                  '  if (unified_md_step.clear) unified_md_step.clear();\n'
                  '  const char* edge_kernel_label = rebuild_topology')
    source = once(source, '    if (graph_eligible) {\n      cudaGraph_t graph=nullptr;',
                  '    if (graph_eligible) {\n'
                  '      if (unified_md_step.integrate) unified_md_step.integrate();\n'
                  '      cudaGraph_t graph=nullptr;')
    source = once(source, 'std::fprintf(stderr,"MLIP_GRAPH_CAPTURE nodes=%zu scope=pair\\n",nodes);',
                  'std::fprintf(stderr,"MLIP_GRAPH_CAPTURE nodes=%zu scope=%s\\n",nodes,md ? "md" : "pair");')
    source = once(source, '      ++graph_state->captures;',
                  '      ++graph_state->captures;\n'
                  '      unified_md_step.captured=true;\n'
                  '      if (md) {unified_md_step.advanced=true; ++graph_state->integrated;}')
    return source


RUN_GUARD = r'''
  const char* md_setting=std::getenv("MLIP_MD_GRAPH");
  const bool md_requested=md_setting && !std::strcmp(md_setting,"1");
  const char* audit_setting=std::getenv("MLIP_MD_AUDIT");
  const bool md_audit=audit_setting && !std::strcmp(audit_setting,"1");
  bool allow_md=comm->nprocs==1 && atom->molecular==Atom::ATOMIC && !force->kspace
      && !triclinic && !domain->box_change && domain->dimension==3
      && domain->xperiodic && domain->yperiodic && domain->zperiodic
      && !external_force_clear && !torqueflag && !extraflag && !neighbor->includegroup
      && !timer->has_timeout() && pair_compute_flag && force->pair_style
      && !std::strcmp(force->pair_style,"symmetrix/mace/float32/kk")
      && modify->nfix==2 && !n_post_integrate && !n_pre_exchange && !n_pre_neighbor
      && !n_post_neighbor && !n_pre_force && !n_post_force && !n_pre_reverse;
  int nve=0, sampled=0;
  for (int k=0;k<modify->nfix;++k) {
    const auto* fix=modify->fix[k];
    if ((!std::strcmp(fix->style,"nve/kk") || !std::strcmp(fix->style,"nve/kk/device"))
        && fix->igroup==0) ++nve;
    if (!std::strcmp(fix->style,"xl/pair/observables") && fix->igroup==0
        && fix->datamask_read==EMPTY_MASK && fix->datamask_modify==EMPTY_MASK) ++sampled;
  }
  const char* pair_setting=std::getenv("MLIP_GRAPH_REPLAY");
  allow_md=allow_md && nve==1 && sampled==1;
  if (md_requested && (!allow_md || !pair_setting || std::strcmp(pair_setting,"1")))
    error->all(FLERR,"MD Graph requires one rank, atomic fixed periodic orthogonal cell, FP32 pair Graph, all-atom nve/kk and only xl/pair/observables");
  if (md_requested) std::fprintf(stderr,"MLIP_MD_GRAPH_RUN steps=%d\n",n);
  bool initial_done=false;
  unified_md_step={};
'''


BEFORE_FORCE = r'''
    unified_md_step={};
    const bool md_eligible=md_requested && i<n-1 && ntimestep!=output->next
        && !nflag && !fuse_integrate && !fuse_force_clear;
    if (md_eligible) {
      unified_md_step.clear=[&](){force_clear();};
      unified_md_step.integrate=[&](){
        modify->final_integrate();
        modify->initial_integrate(vflag);
      };
    } else if (!fuse_force_clear) force_clear();
    decltype(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_x.view_device())) md_before_x;
    decltype(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_v.view_device())) md_before_v;
    if (md_audit) {
      atomKK->sync(Device,X_MASK|V_MASK);
      md_before_x=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_x.view_device());
      md_before_v=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_v.view_device());
    }
'''


AUDIT = r'''
    if (md_audit) {
      const auto hx=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_x.view_device());
      const auto hv=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_v.view_device());
      const auto hf=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_f.view_device());
      const auto ht=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_tag.view_device());
      const auto htype=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_type.view_device());
      const auto rmass=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),atomKK->k_rmass.view_device());
      const std::string filename="md-state-"+std::to_string(ntimestep)+".txt";
      auto* out=std::fopen(filename.c_str(),"w");
      if (!out) error->all(FLERR,"Cannot write MD Graph audit state");
      std::fprintf(out,"# %d %d %d %d %.17g %.17g %.17g",nflag,int(unified_md_step.advanced),
          int(unified_md_step.replayed),int(unified_md_step.captured),update->dt,force->ftm2v,force->pair->eng_vdwl);
      const double pressure=force->nktv2p/(domain->xprd*domain->yprd*domain->zprd);
      for (int k=0;k<6;++k) std::fprintf(out," %.17g",force->pair->virial[k]*pressure);
      std::fprintf(out," %.17g %.17g %.17g\n",domain->xprd,domain->yprd,domain->zprd);
      for (int k=0;k<atom->nlocal;++k) {
        std::fprintf(out,"%ld %d",long(ht(k)),int(htype(k)));
        for (int d=0;d<3;++d) std::fprintf(out," %.17g",double(md_before_x(k,d)));
        for (int d=0;d<3;++d) std::fprintf(out," %.17g",double(hf(k,d)));
        for (int d=0;d<3;++d) std::fprintf(out," %.17g",double(md_before_v(k,d)));
        for (int d=0;d<3;++d) std::fprintf(out," %.17g",double(hv(k,d)));
        for (int d=0;d<3;++d) std::fprintf(out," %.17g",double(hx(k,d)));
        // An empty Kokkos mirror can have a non-null allocation. Use LAMMPS'
        // actual per-atom-mass flag, not the mirror's data pointer.
        std::fprintf(out," %.17g\n",double(atom->rmass ? rmass(k) : atom->mass[htype(k)]));
      }
      std::fclose(out);
    }
'''


def verlet_source(source):
    source = '#include "unified_md_step.h"\n#include "fix.h"\n#include "error.h"\n#include <cstdlib>\n#include <cstring>\n#include <cstdio>\n#include <string>\n' + source
    start = source.index('void VerletKokkos::run(int n)')
    head, body = source[:start], source[start:]
    body = once(body, '  timer->init_timeout();', RUN_GUARD+'\n  timer->init_timeout();')
    body = once(body, '    if (!fuse_integrate)\n      modify->initial_integrate(vflag);',
                '    if (!fuse_integrate && !initial_done)\n      modify->initial_integrate(vflag);\n'
                '    initial_done=false;')
    body = once(body, '    if (!fuse_force_clear)\n      force_clear();', BEFORE_FORCE)
    body = once(body, '      atomKK->modified(force->pair->execution_space,force->pair->datamask_modify);',
                '      atomKK->modified(force->pair->execution_space,force->pair->datamask_modify);\n'
                '      if (unified_md_step.advanced) atomKK->modified(Device,X_MASK|V_MASK|F_MASK);')
    body = once(body, '    if (fuse_integrate) modify->fused_integrate(vflag);\n    else modify->final_integrate();',
                '    if (unified_md_step.advanced) initial_done=true;\n'
                '    else if (fuse_integrate) modify->fused_integrate(vflag);\n'
                '    else modify->final_integrate();\n'+AUDIT)
    body = once(body, '  atomKK->sync(Host,ALL_MASK);\n  lmp->kokkos->auto_sync = 1;\n}',
                '  unified_md_step={};\n  atomKK->sync(Host,ALL_MASK);\n  lmp->kokkos->auto_sync = 1;\n}')
    return head+body
