"""Optional exact FP32 radial-table permutation for vector coefficient loads."""
from build_unified import once

def lifecycle_source(source):
    key='''    auto new_A0_splines = RadialFunctionSetKokkos<double>();'''
    insertion='''    // Only readers declaring this layout may see the permuted coefficient data.
    bool r1_aos4=false,r1_path4=false;
    {
        std::ifstream input(jit_cuda_plugin_path(),std::ios::binary);
        const std::string elf((std::istreambuf_iterator<char>(input)),{});
        r1_aos4=elf.find("mlip_xl_r1_aos4_v1")!=std::string::npos;
        r1_path4=elf.find("mlip_xl_r1_path4_v1")!=std::string::npos;
    }
    if (r1_aos4 || r1_path4) {
        if (sizeof(Precision)!=4 || single_layer_readout || streamed_edges_mode()!="direct")
            throw std::runtime_error("R1 AOS4 requires FP32 direct two-layer generated execution");
        const size_t functions=R1_values.front().size();
        const size_t intervals=spline_nodes-1;
        if (r1_path4 && functions%128) throw std::runtime_error("R1 path layout requires Medium channels");
        const size_t rows=R1_values.size();
        const size_t count=rows*intervals*4*functions;
        using Flat=Kokkos::View<Precision*>;
        using Borrowed=Kokkos::View<Precision*,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        Borrowed coefficients(const_cast<Precision*>(new_radial_1.coefficient_data()),count);
        Flat reordered(Kokkos::view_alloc(Kokkos::WithoutInitializing,"R1 AOS4 temporary"),count);
        Kokkos::parallel_for("R1 exact coefficient layout",Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0,count),
            KOKKOS_LAMBDA(const size_t target) {
                const size_t coefficient=target%4;
                const size_t function=r1_path4 ? ((target/4)%128 + (target/(4*128*intervals*rows))*128) : (target/4)%functions;
                const size_t row_interval=r1_path4 ? (target/(4*128))%(intervals*rows) : target/(4*functions);
                reordered(target)=coefficients((row_interval*4+coefficient)*functions+function);
            });
        Kokkos::deep_copy(coefficients,reordered);
        std::fprintf(stderr,"MLIP_R1_LAYOUT %s rows=%zu intervals=%zu functions=%zu bytes=%zu\\n",r1_path4 ? "path4" : "aos4",rows,intervals,functions,count*sizeof(Precision));
    }
'''
    return once(source,key,insertion+key)

def r0_lifecycle_source(source):
    key='''    auto R1_values = std::vector<std::vector<std::vector<double>>>();'''
    insertion='''    bool r0_aos4=false;
    {
        std::ifstream input(r0_device_module_path(),std::ios::binary);
        const std::string elf((std::istreambuf_iterator<char>(input)),{});
        r0_aos4=elf.find("mlip_xl_r0_aos4_v1")!=std::string::npos;
    }
    if (r0_aos4) {
        if (sizeof(Precision)!=4 || streamed_edges_mode()!="direct")
            throw std::runtime_error("R0 AOS4 requires FP32 direct generated execution");
        const size_t functions=R0_functions,intervals=spline_nodes-1;
        const size_t count=size_t(r0_rows)*intervals*4*functions;
        using Flat=Kokkos::View<Precision*>;
        using Borrowed=Kokkos::View<Precision*,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        Borrowed coefficients(new_R0_coefficients.data(),count);
        Flat reordered(Kokkos::view_alloc(Kokkos::WithoutInitializing,"R0 AOS4 temporary"),count);
        Kokkos::parallel_for("R0 exact coefficient layout",Kokkos::RangePolicy<Kokkos::IndexType<size_t>>(0,count),
            KOKKOS_LAMBDA(const size_t target) {
                const size_t coefficient=target%4;
                const size_t function=(target/4)%functions;
                const size_t row_interval=target/(4*functions);
                reordered(target)=coefficients((row_interval*4+coefficient)*functions+function);
            });
        Kokkos::deep_copy(coefficients,reordered);
        std::fprintf(stderr,"MLIP_R0_LAYOUT aos4 rows=%d intervals=%zu functions=%zu bytes=%zu\\n",r0_rows,intervals,functions,count*sizeof(Precision));
    }
'''
    return once(source,key,insertion+key)
