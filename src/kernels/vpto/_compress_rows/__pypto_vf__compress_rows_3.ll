; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat>, <128 x bfloat>)

declare <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.f8e4m32f32.x(<256 x float8e4m3>, <256 x i1>, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

define void @__pypto_vf__compress_rows_3(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 5760
  %3 = getelementptr float, ptr addrspace(6) %0, i64 512
  %4 = getelementptr float, ptr addrspace(6) %0, i64 3136
  %5 = getelementptr i8, ptr addrspace(6) %0, i64 28928
  %6 = getelementptr bfloat, ptr addrspace(6) %0, i64 2048
  br label %7

7:                                                ; preds = %aivscope.latch, %1
  %8 = phi i64 [ %120, %aivscope.latch ], [ 0, %1 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %121

10:                                               ; preds = %7
  %11 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %2, i32 896, i32 14, i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %14 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %15 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %16 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %11, <256 x i1> %12, i32 0)
  %17 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %14, <256 x i1> %13)
  %18 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %3, <64 x i32> %14, <256 x i1> %13)
  %19 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %16, <64 x float> %16)
  %20 = extractvalue { <64 x float>, <64 x float> } %19, 0
  %21 = extractvalue { <64 x float>, <64 x float> } %19, 1
  %22 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %17, <256 x i1> %13)
  %23 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %18, <256 x i1> %13)
  %24 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %21, <64 x float> %18, <256 x i1> %13)
  %25 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %21, <64 x float> %17, <256 x i1> %13)
  %26 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %22, <64 x float> %24, <256 x i1> %13)
  %27 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %23, <64 x float> %25, <256 x i1> %13)
  %28 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %26, <64 x float> %27)
  %29 = extractvalue { <64 x float>, <64 x float> } %28, 0
  %30 = extractvalue { <64 x float>, <64 x float> } %28, 1
  %31 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %29, <256 x i1> %15, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %31, ptr addrspace(6) %2, i32 896, i32 7, i32 0, <256 x i1> %15)
  call void @llvm.hivm.mem.bar.vst.vld()
  %32 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %33 = getelementptr bfloat, ptr addrspace(6) %2, i64 0
  %34 = getelementptr float, ptr addrspace(6) %4, i64 0
  %35 = getelementptr i8, ptr addrspace(6) %5, i64 0
  %36 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %12, i32 1)
  %37 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32767, <256 x i1> %12, i32 1)
  %38 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %39 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %15, i32 1)
  %40 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %15, i32 1)
  %41 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e-01, <256 x i1> %15, i32 1)
  %42 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %15, i32 1)
  %43 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 7.500000e-01, <256 x i1> %15, i32 1)
  %44 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %15, i32 1)
  %45 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.250000e+00, <256 x i1> %15, i32 1)
  %46 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %15, i32 1)
  %47 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.750000e+00, <256 x i1> %15, i32 1)
  %48 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %15, i32 1)
  %49 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e+00, <256 x i1> %15, i32 1)
  %50 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 5, <256 x i1> %15, i32 1)
  %51 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %32, i16 4, <256 x i1> %12)
  %52 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %53 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 3.500000e+00, <256 x i1> %15, i32 1)
  %54 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 6, <256 x i1> %15, i32 1)
  %55 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e+00, <256 x i1> %15, i32 1)
  %56 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %15, i32 1)
  %57 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %15, i32 1)
  br label %58

58:                                               ; preds = %64, %10
  %59 = phi i16 [ %115, %64 ], [ 0, %10 ]
  %60 = phi ptr addrspace(6) [ %67, %64 ], [ %33, %10 ]
  %61 = phi ptr addrspace(6) [ %86, %64 ], [ %34, %10 ]
  %62 = phi ptr addrspace(6) [ %114, %64 ], [ %35, %10 ]
  %63 = icmp slt i16 %59, 8
  br i1 %63, label %64, label %116

64:                                               ; preds = %58
  %65 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %60, i32 128, i32 0, i32 1)
  %66 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %65, 0
  %67 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %65, 1
  %68 = bitcast <128 x bfloat> %66 to <128 x i16>
  %69 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %68, <128 x i16> %37, <256 x i1> %38)
  %70 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat> %36, <128 x bfloat> %66)
  %71 = extractvalue { <128 x bfloat>, <128 x bfloat> } %70, 0
  %72 = extractvalue { <128 x bfloat>, <128 x bfloat> } %70, 1
  %73 = call <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16> %69, <256 x i1> %38)
  %74 = bitcast <128 x bfloat> %71 to <64 x float>
  %75 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %73, <128 x i16> %51)
  %76 = bitcast <128 x i16> %75 to <128 x bfloat>
  %77 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat> %36, <128 x bfloat> %76)
  %78 = extractvalue { <128 x bfloat>, <128 x bfloat> } %77, 0
  %79 = extractvalue { <128 x bfloat>, <128 x bfloat> } %77, 1
  %80 = bitcast <128 x bfloat> %78 to <64 x float>
  %81 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %80, float 0x3FC5555560000000, <256 x i1> %15)
  %82 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %81, float 0x3F60000000000000, <256 x i1> %15)
  %83 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %82, float 4.480000e+02, <256 x i1> %15)
  %84 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %83, <256 x i1> %15, i32 0, i32 0, i32 0)
  %85 = call <64 x float> @llvm.hivm.vcvtff.f8e4m32f32.x(<256 x float8e4m3> %84, <256 x i1> %52, i32 0)
  %86 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %85, ptr addrspace(6) %61, i32 256, i32 2, i32 1, <256 x i1> %15)
  %87 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %39, <64 x float> %85, <256 x i1> %15)
  %88 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %74, <64 x float> %87, <256 x i1> %15)
  %89 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %88, <256 x i1> %15)
  %90 = bitcast <64 x float> %88 to <64 x i32>
  %91 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %90, i16 28, <256 x i1> %15)
  %92 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %91, <64 x i32> %57, <256 x i1> %15)
  %93 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %89, <64 x float> %41, <256 x i1> %15)
  %94 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %42, <64 x i32> %40, <256 x i1> %93)
  %95 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %89, <64 x float> %43, <256 x i1> %15)
  %96 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %44, <64 x i32> %94, <256 x i1> %95)
  %97 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %89, <64 x float> %45, <256 x i1> %15)
  %98 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %46, <64 x i32> %96, <256 x i1> %97)
  %99 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %89, <64 x float> %47, <256 x i1> %15)
  %100 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %48, <64 x i32> %98, <256 x i1> %99)
  %101 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %89, <64 x float> %49, <256 x i1> %15)
  %102 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %50, <64 x i32> %100, <256 x i1> %101)
  %103 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %89, <64 x float> %53, <256 x i1> %15)
  %104 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %89, <64 x float> %55, <256 x i1> %15)
  %105 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %54, <64 x i32> %102, <256 x i1> %103)
  %106 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %56, <64 x i32> %105, <256 x i1> %104)
  %107 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %106, <64 x i32> %92, <256 x i1> %15)
  %108 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %107, <64 x i32> %107)
  %109 = extractvalue { <64 x i32>, <64 x i32> } %108, 0
  %110 = extractvalue { <64 x i32>, <64 x i32> } %108, 1
  %111 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %110, i16 4, <256 x i1> %13)
  %112 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %109, <64 x i32> %111, <256 x i1> %13)
  %113 = bitcast <64 x i32> %112 to <256 x i8>
  %114 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8> %113, ptr addrspace(6) %62, i32 32, i32 12, i32 1, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vst.vld()
  %115 = add i16 %59, 1
  br label %58

116:                                              ; preds = %58
  call void @llvm.hivm.mem.bar.vst.vld()
  %117 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %14, i16 4, <256 x i1> %15)
  %118 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %4, <64 x i32> %117, <256 x i1> %13)
  %119 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %118, <256 x i1> %15, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %119, ptr addrspace(6) %6, i32 0, i32 7, i32 0, <256 x i1> %13)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %116
  %120 = add i64 %8, 1
  br label %7, !llvm.loop !1

121:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
