; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b8.v300(i32)

declare { <256 x i8>, ptr addrspace(6) } @llvm.hivm.vsldb.post.v256i8(ptr addrspace(6), i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_hc_attention_input_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i8, ptr addrspace(6) %0, i64 94848
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %28, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %29

7:                                                ; preds = %4
  %8 = getelementptr i8, ptr addrspace(6) %3, i64 0
  %9 = mul i64 %1, 160
  %10 = call <256 x i1> @llvm.hivm.pset.b8(i32 1)
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b8.v300(i32 32)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  br label %14

14:                                               ; preds = %18, %7
  %15 = phi i16 [ %26, %18 ], [ 0, %7 ]
  %16 = phi ptr addrspace(6) [ %21, %18 ], [ %8, %7 ]
  %17 = icmp slt i16 %15, 5
  br i1 %17, label %18, label %27

18:                                               ; preds = %14
  %19 = call { <256 x i8>, ptr addrspace(6) } @llvm.hivm.vsldb.post.v256i8(ptr addrspace(6) %16, i32 1, i32 1, <256 x i1> %10)
  %20 = extractvalue { <256 x i8>, ptr addrspace(6) } %19, 0
  %21 = extractvalue { <256 x i8>, ptr addrspace(6) } %19, 1
  %22 = sext i16 %15 to i64
  %23 = mul i64 %22, 32
  %24 = add i64 %9, %23
  call void @llvm.hivm.mem.bar.vld.vst()
  %25 = getelementptr i8, ptr addrspace(6) %0, i64 %24
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %20, ptr addrspace(6) %25, i32 0, i32 0, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vv.all()
  %26 = add i16 %15, 1
  br label %14

27:                                               ; preds = %14
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %27
  %28 = add i64 %5, 1
  br label %4, !llvm.loop !1

29:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
