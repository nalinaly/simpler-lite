; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16>, <256 x i1>, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_norm_rope_publish_5(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i16, ptr addrspace(6) %0, i64 12672
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %26, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %27

6:                                                ; preds = %3
  %7 = getelementptr i16, ptr addrspace(6) %2, i64 0
  %8 = getelementptr i8, ptr addrspace(6) %0, i64 0
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 6)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %11

11:                                               ; preds = %16, %6
  %12 = phi i16 [ %24, %16 ], [ 0, %6 ]
  %13 = phi ptr addrspace(6) [ %19, %16 ], [ %7, %6 ]
  %14 = phi ptr addrspace(6) [ %23, %16 ], [ %8, %6 ]
  %15 = icmp slt i16 %12, 8
  br i1 %15, label %16, label %25

16:                                               ; preds = %11
  %17 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %13, i32 32, i32 14, i32 1)
  %18 = extractvalue { <128 x i16>, ptr addrspace(6) } %17, 0
  %19 = extractvalue { <128 x i16>, ptr addrspace(6) } %17, 1
  %20 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %18, i16 7, <256 x i1> %9)
  %21 = call <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16> %20, <256 x i1> %10, i32 0)
  %22 = bitcast <64 x i32> %21 to <256 x i8>
  %23 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8> %22, ptr addrspace(6) %14, i32 32, i32 12, i32 1, <256 x i1> %9)
  %24 = add i16 %12, 1
  br label %11

25:                                               ; preds = %11
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %25
  %26 = add i64 %4, 1
  br label %3, !llvm.loop !1

27:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
