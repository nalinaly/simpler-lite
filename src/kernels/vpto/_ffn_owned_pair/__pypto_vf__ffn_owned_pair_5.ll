; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v64f32.v300(<64 x float>, ptr addrspace(6), <64 x i32>, <256 x i1>) #0

define void @__pypto_vf__ffn_owned_pair_5(ptr addrspace(6) %0, i64 %1) #1 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 48736
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %14, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %15

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = add i64 %1, 1
  %10 = trunc i64 %9 to i32
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %12 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 0, i32 0, i32 0)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %10, <256 x i1> %8, i32 1)
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %12, ptr addrspace(6) %0, <64 x i32> %13, <256 x i1> %11)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
  %14 = add i64 %5, 1
  br label %4, !llvm.loop !1

15:                                               ; preds = %4
  ret void
}

attributes #0 = { nounwind writeonly argmemonly }
attributes #1 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
