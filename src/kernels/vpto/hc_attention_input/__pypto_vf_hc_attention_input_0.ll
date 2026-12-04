; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_hc_attention_input_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 20480
  %3 = getelementptr float, ptr addrspace(6) %0, i64 20496
  %4 = getelementptr float, ptr addrspace(6) %0, i64 20488
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 46144
  %6 = getelementptr bfloat, ptr addrspace(6) %0, i64 41024
  br label %7

7:                                                ; preds = %aivscope.latch, %1
  %8 = phi i64 [ %102, %aivscope.latch ], [ 0, %1 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %103

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = getelementptr bfloat, ptr addrspace(6) %5, i64 0
  %13 = getelementptr float, ptr addrspace(6) %0, i64 0
  %14 = getelementptr float, ptr addrspace(6) %0, i64 5120
  %15 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %16 = getelementptr float, ptr addrspace(6) %0, i64 15360
  %17 = getelementptr bfloat, ptr addrspace(6) %6, i64 0
  %18 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 0, i32 3, i32 0)
  %19 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 0, i32 3, i32 0)
  %20 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 16, i32 3, i32 0)
  %21 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 32, i32 3, i32 0)
  %22 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 48, i32 3, i32 0)
  %23 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 0, i32 3, i32 0)
  %24 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 4, i32 3, i32 0)
  %25 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 4, i32 3, i32 0)
  %26 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 20, i32 3, i32 0)
  %27 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 36, i32 3, i32 0)
  %28 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 52, i32 3, i32 0)
  %29 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 4, i32 3, i32 0)
  %30 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 8, i32 3, i32 0)
  %31 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 8, i32 3, i32 0)
  %32 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 24, i32 3, i32 0)
  %33 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 40, i32 3, i32 0)
  %34 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %35 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 56, i32 3, i32 0)
  %36 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 8, i32 3, i32 0)
  %37 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 12, i32 3, i32 0)
  %38 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 12, i32 3, i32 0)
  %39 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 28, i32 3, i32 0)
  %40 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 44, i32 3, i32 0)
  %41 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 60, i32 3, i32 0)
  %42 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 12, i32 3, i32 0)
  %43 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %11, i32 1)
  br label %44

44:                                               ; preds = %53, %10
  %45 = phi i16 [ %100, %53 ], [ 0, %10 ]
  %46 = phi ptr addrspace(6) [ %56, %53 ], [ %12, %10 ]
  %47 = phi ptr addrspace(6) [ %60, %53 ], [ %13, %10 ]
  %48 = phi ptr addrspace(6) [ %63, %53 ], [ %14, %10 ]
  %49 = phi ptr addrspace(6) [ %66, %53 ], [ %15, %10 ]
  %50 = phi ptr addrspace(6) [ %85, %53 ], [ %16, %10 ]
  %51 = phi ptr addrspace(6) [ %99, %53 ], [ %17, %10 ]
  %52 = icmp slt i16 %45, 80
  br i1 %52, label %53, label %101

53:                                               ; preds = %44
  %54 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %46, i32 128, i32 14, i32 1)
  %55 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %54, 0
  %56 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %54, 1
  %57 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %55, <256 x i1> %34, i32 0)
  %58 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %47, i32 256, i32 0, i32 1)
  %59 = extractvalue { <64 x float>, ptr addrspace(6) } %58, 0
  %60 = extractvalue { <64 x float>, ptr addrspace(6) } %58, 1
  %61 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %48, i32 256, i32 0, i32 1)
  %62 = extractvalue { <64 x float>, ptr addrspace(6) } %61, 0
  %63 = extractvalue { <64 x float>, ptr addrspace(6) } %61, 1
  %64 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %49, i32 256, i32 0, i32 1)
  %65 = extractvalue { <64 x float>, ptr addrspace(6) } %64, 0
  %66 = extractvalue { <64 x float>, ptr addrspace(6) } %64, 1
  %67 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %18, <256 x i1> %11)
  %68 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %67, <64 x float> %59, <64 x float> %19, <256 x i1> %11)
  %69 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %68, <64 x float> %62, <64 x float> %20, <256 x i1> %11)
  %70 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %69, <64 x float> %65, <64 x float> %21, <256 x i1> %11)
  %71 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %24, <256 x i1> %11)
  %72 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %71, <64 x float> %59, <64 x float> %25, <256 x i1> %11)
  %73 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %72, <64 x float> %62, <64 x float> %26, <256 x i1> %11)
  %74 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %73, <64 x float> %65, <64 x float> %27, <256 x i1> %11)
  %75 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %30, <256 x i1> %11)
  %76 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %37, <256 x i1> %11)
  %77 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %75, <64 x float> %59, <64 x float> %31, <256 x i1> %11)
  %78 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %76, <64 x float> %59, <64 x float> %38, <256 x i1> %11)
  %79 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %77, <64 x float> %62, <64 x float> %32, <256 x i1> %11)
  %80 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %78, <64 x float> %62, <64 x float> %39, <256 x i1> %11)
  %81 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %79, <64 x float> %65, <64 x float> %33, <256 x i1> %11)
  %82 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %80, <64 x float> %65, <64 x float> %40, <256 x i1> %11)
  %83 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %50, i32 256, i32 0, i32 1)
  %84 = extractvalue { <64 x float>, ptr addrspace(6) } %83, 0
  %85 = extractvalue { <64 x float>, ptr addrspace(6) } %83, 1
  %86 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %70, <64 x float> %84, <64 x float> %22, <256 x i1> %11)
  %87 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %74, <64 x float> %84, <64 x float> %28, <256 x i1> %11)
  %88 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %81, <64 x float> %84, <64 x float> %35, <256 x i1> %11)
  %89 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %82, <64 x float> %84, <64 x float> %41, <256 x i1> %11)
  %90 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %86, <64 x float> %23, <256 x i1> %11)
  %91 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %43, <64 x float> %90, <256 x i1> %11)
  %92 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %87, <64 x float> %29, <256 x i1> %11)
  %93 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %88, <64 x float> %36, <256 x i1> %11)
  %94 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %89, <64 x float> %42, <256 x i1> %11)
  %95 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %91, <64 x float> %92, <256 x i1> %11)
  %96 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %95, <64 x float> %93, <256 x i1> %11)
  %97 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %96, <64 x float> %94, <256 x i1> %11)
  %98 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %97, <256 x i1> %11, i32 0, i32 0, i32 0)
  %99 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %98, ptr addrspace(6) %51, i32 128, i32 7, i32 1, <256 x i1> %11)
  %100 = add i16 %45, 1
  br label %44

101:                                              ; preds = %44
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %101
  %102 = add i64 %8, 1
  br label %7, !llvm.loop !1

103:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
