; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__ffn_owned_pair_9(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 28224
  %3 = getelementptr float, ptr addrspace(6) %0, i64 20544
  %4 = getelementptr float, ptr addrspace(6) %0, i64 48768
  %5 = getelementptr float, ptr addrspace(6) %0, i64 25664
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %49, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %50

9:                                                ; preds = %6
  %10 = getelementptr float, ptr addrspace(6) %0, i64 64
  %11 = getelementptr float, ptr addrspace(6) %0, i64 576
  %12 = getelementptr float, ptr addrspace(6) %0, i64 1088
  %13 = getelementptr float, ptr addrspace(6) %0, i64 1600
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %15 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %16 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 2048, i32 0, i32 0)
  %17 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 4096, i32 0, i32 0)
  %18 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 6144, i32 0, i32 0)
  br label %19

19:                                               ; preds = %30, %9
  %20 = phi i16 [ %47, %30 ], [ 0, %9 ]
  %21 = phi <64 x float> [ %43, %30 ], [ %15, %9 ]
  %22 = phi <64 x float> [ %44, %30 ], [ %16, %9 ]
  %23 = phi <64 x float> [ %45, %30 ], [ %17, %9 ]
  %24 = phi <64 x float> [ %46, %30 ], [ %18, %9 ]
  %25 = phi ptr addrspace(6) [ %33, %30 ], [ %10, %9 ]
  %26 = phi ptr addrspace(6) [ %36, %30 ], [ %11, %9 ]
  %27 = phi ptr addrspace(6) [ %39, %30 ], [ %12, %9 ]
  %28 = phi ptr addrspace(6) [ %42, %30 ], [ %13, %9 ]
  %29 = icmp slt i16 %20, 7
  br i1 %29, label %30, label %48

30:                                               ; preds = %19
  %31 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 256, i32 0, i32 1)
  %32 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 0
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 1
  %34 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %26, i32 256, i32 0, i32 1)
  %35 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 0
  %36 = extractvalue { <64 x float>, ptr addrspace(6) } %34, 1
  %37 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %27, i32 256, i32 0, i32 1)
  %38 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 0
  %39 = extractvalue { <64 x float>, ptr addrspace(6) } %37, 1
  %40 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %28, i32 256, i32 0, i32 1)
  %41 = extractvalue { <64 x float>, ptr addrspace(6) } %40, 0
  %42 = extractvalue { <64 x float>, ptr addrspace(6) } %40, 1
  %43 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %21, <64 x float> %32, <256 x i1> %14)
  %44 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %22, <64 x float> %35, <256 x i1> %14)
  %45 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %23, <64 x float> %38, <256 x i1> %14)
  %46 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %24, <64 x float> %41, <256 x i1> %14)
  %47 = add i16 %20, 1
  br label %19

48:                                               ; preds = %19
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %21, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %14)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %22, ptr addrspace(6) %3, i32 0, i32 2, i32 0, <256 x i1> %14)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %23, ptr addrspace(6) %4, i32 0, i32 2, i32 0, <256 x i1> %14)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %24, ptr addrspace(6) %5, i32 0, i32 2, i32 0, <256 x i1> %14)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %48
  %49 = add i64 %7, 1
  br label %6, !llvm.loop !1

50:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
