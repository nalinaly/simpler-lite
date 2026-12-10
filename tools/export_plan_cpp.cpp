// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
// 离线读取 SLITEC02。导出和回读都复用设备 ABI，所有偏移均以字节为单位。
#include "plan_builder.h"
#include "records.h"
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

using namespace lite;
using namespace lite::plan;
namespace {
using Tensor = simpler::hbg::Tensor;
using Key = std::pair<uint32_t, uint16_t>;
const char *roles[] = {"AIC", "AIV0", "AIV1"};
const char *types[] = {"FLOAT32", "FLOAT16", "INT32",  "INT16", "INT8",      "UINT8",   "BFLOAT16", "INT64",
                       "UINT64",  "UINT16",  "UINT32", "BOOL",  "FP8E4M3FN", "FP8E8M0", "FP4E2M1",  "FP8E5M2"};

template <class T> std::string list(const T *values, size_t n) {
    std::ostringstream s;
    s << '{';
    for (size_t i = 0; i < n; ++i)
        s << (i ? ", " : "") << +values[i];
    s << '}';
    return s.str();
}
bool identifier(const std::string &s) {
    auto letter = [](unsigned char c) { return std::isalpha(c) || c == '_'; };
    return !s.empty() && letter(s.front()) &&
           std::all_of(s.begin(), s.end(), [&](unsigned char c) { return letter(c) || std::isdigit(c); });
}
std::string bits(uint16_t f) {
    static const char *names[] = {"SYNC_START", "BARRIER_ONLY_COMPLETION", "CONTROL",     "SINK",
                                  "PREDICATE",  "FANIN",           "INPUT_OWNER", "INPUT_FOLLOWER",
                                  "INLINE_WAIT", "PREFETCH_SUCCESSOR", "ZERO_MIX_DELTA", "PACED_WAIT",
                                  "BARRIER_RECEIVE", "COMPLETION_BARRIER"};
    std::string result;
    for (unsigned i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        const auto bit = 1u << (2 + i);
        if (f & bit) {
            if (!result.empty())
                result += " | ";
            result += std::string("CALENDAR_EXEC_") + names[i];
            f &= ~bit;
        }
    }
    require(f == 0, "无法识别的执行标志");
    return result.empty() ? "0" : result;
}

struct DecodedRow {
    uint32_t task, join_or_assignment, function;
    CalendarExecutionRow row;
};
struct Range {
    uint32_t worker;
    CalendarRange wire;
    std::vector<DecodedRow> rows;
};
struct Dispatch {
    uint32_t relative, arguments, slot;
    uint16_t blocks;
    CalendarDispatch wire;
};
class Reader {
public:
    ModelPlan p;
    PercounterControl ctl;
    CalendarRangeHeader cal;
    std::map<uint32_t, Relocation> refs;
    std::vector<Range> ranges;
    std::map<Key, Dispatch> dispatches;
    std::map<uint32_t, CalendarExecutionExtra> extras;
    std::map<uint32_t, CalendarLocalJoin> joins;
    std::map<uint32_t, uint32_t> task_args;

    template <class T> T read(size_t off) const {
        require(off <= p.image.size() && sizeof(T) <= p.image.size() - off, "输入模型的偏移越界");
        T v;
        std::memcpy(static_cast<void *>(&v), p.image.data() + off, sizeof(T));
        return v;
    }
    template <class T> T calendar(size_t rel) const { return read<T>(ctl.calendar_offset + rel); }
    const Relocation &ref(size_t at, AddressKind kind) const {
        auto it = refs.find(at);
        require(it != refs.end() && it->second.kind == kind, "缺少预期类型的地址绑定");
        return it->second;
    }
    explicit Reader(const std::string &file)
        : p(load_model_archive(file)), ctl(read<PercounterControl>(0)), cal(calendar<CalendarRangeHeader>(0)) {
        require(ctl.calendar_offset < p.stats && ctl.image_bytes <= p.stats && ctl.task_count <= 65535 &&
                    cal.worker_count == workers && cal.notify_slots_count == p.slots &&
                    !cal.has_deferred_tasks && !cal.patch_offset &&
                    !cal.sample_index_offset,
                "需要单阶段 A5 C2A 的无 peer 日历");
        for (auto r : p.patches) {
            require(r.field % 8 == 0 && read<uint64_t>(r.field) == 0 && refs.emplace(r.field, r).second,
                    "重复或无效的地址绑定");
            if (r.kind == AddressKind::Workspace)
                require(!r.index && r.offset < p.workspace_bytes, "工作区引用越界");
            else if (r.kind == AddressKind::Input)
                require(r.index < p.inputs.size() && r.offset < p.inputs[r.index].bytes, "张量引用越界");
            else
                require(r.kind == AddressKind::Notify && r.index < p.slots && r.offset < 32, "通知引用越界");
        }
        auto notify_slot = [&](uint32_t at, uint32_t alias) {
            if (!refs.count(at)) {
                require(read<uint64_t>(at) == 0, "预期为空的完成通知");
                return UINT32_MAX;
            }
            const auto &binding = ref(at, AddressKind::Notify);
            require(binding.offset == alias, "完成通知的别名错误");
            return binding.index;
        };
        size_t members = 0;
        uint32_t begin = 0;
        require(calendar<uint32_t>(cal.worker_index_offset) == 0, "无效的核索引");
        for (uint32_t w = 0; w < workers; ++w) {
            const auto end = calendar<uint32_t>(cal.worker_index_offset + (w + 1) * 4);
            require(begin <= end && end <= cal.range_count, "无效的核区间");
            for (; begin < end; ++begin) {
                const auto r =
                    calendar<CalendarRange>(cal.range_offset + size_t(begin) * sizeof(CalendarRange));
                require(r.row_count && r.row_count <= p.members - members && !r.pmu_offset &&
                            r.flags == CALENDAR_RANGE_PLAIN_CALLS, "不支持的日历区间");
                Range run{w, r, {}};
                for (uint32_t j = 0; j < r.row_count; ++j) {
                    const uint32_t at = r.rows_offset + j * sizeof(CalendarExecutionRow);
                    auto row = calendar<CalendarExecutionRow>(at);
                    const uint16_t role = row.flags & CALENDAR_EXEC_ROLE_MASK;
                    const uint32_t dr = r.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers);
                    auto d = calendar<CalendarDispatch>(dr);
                    const auto ea = r.binding_offset + d.extra_offset;
                    auto extra = calendar<CalendarExecutionExtra>(ea);
                    require(role < 3 && extra.task_id < ctl.task_count && row.block_index < row.block_count &&
                                d.kernel_entry > 0 && d.kernel_entry <= UINT32_MAX,
                            "无效的业务成员");
                    uint32_t a = ref(ctl.calendar_offset + dr + offsetof(CalendarDispatch, args_address),
                                     AddressKind::Workspace)
                                     .offset;
                    const uint32_t slot = notify_slot(ctl.calendar_offset + dr + offsetof(CalendarDispatch, done_add_cmd), 8);
                    require(d.profile_task_id == extra.task_id, "业务编号与分发项不符");
                    uint32_t mix = row.mix_delta;
                    if (mix && !(row.flags & (CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER |
                                              CALENDAR_EXEC_INPUT_FOLLOWER))) {
                        require(mix <= UINT32_MAX - at, "会合偏移越界");
                        mix += at;
                        joins.emplace(mix, calendar<CalendarLocalJoin>(mix));
                    }
                    extras.emplace(ea, extra);
                    auto &dispatch =
                        dispatches
                            .emplace(Key{extra.task_id, role}, Dispatch{dr, a, slot, row.block_count, d})
                            .first->second;
                    require(dispatch.relative == dr && dispatch.blocks == row.block_count,
                            "同一任务角色使用不同分发项");
                    require(task_args.emplace(extra.task_id, a).first->second == a, "任务参数地址不一致");
                    run.rows.push_back({extra.task_id, mix, static_cast<uint32_t>(d.kernel_entry - 1), row});
                }
                members += r.row_count;
                ranges.push_back(std::move(run));
            }
        }
        require(begin == cal.range_count && members == p.members, "日历成员数量不匹配");
        // 主仓在 row 表之后保存全部 MIX join。硬屏障接替会合后，部分项不再被行引用。
        uint32_t join_at = 0;
        for (const auto &run : ranges)
            join_at = std::max(join_at, static_cast<uint32_t>(run.wire.rows_offset + run.rows.size() * sizeof(CalendarExecutionRow)));
        for (const auto &[task, args] : task_args) {
            const auto first = dispatches.lower_bound({task, 0});
            const auto last = dispatches.upper_bound({task, 2});
            if (std::distance(first, last) < 2) continue;
            for (uint32_t block = 0; block < first->second.blocks; ++block, join_at += sizeof(CalendarLocalJoin))
                joins.emplace(join_at, calendar<CalendarLocalJoin>(join_at));
        }
    }
    std::vector<uint32_t> views(uint32_t args) const {
        std::vector<uint32_t> views;
        for (uint32_t i = 0; i < 48 && refs.count(args + i * 8); ++i)
            views.push_back(ref(args + i * 8, AddressKind::Workspace).offset);
        return views;
    }
    // 对齐填充和张量非活动维度从未被设备读取。比较时仅将这些字节清零。
    void clear_unused_bytes() {
        for (size_t i = 0; i < ranges.size(); ++i) {
            auto *range = p.image.data() + ctl.calendar_offset + cal.range_offset + i * sizeof(CalendarRange);
            std::fill(range + offsetof(CalendarRange, flags) + sizeof(CalendarRange::flags),
                      range + sizeof(CalendarRange), 0);
        }
        for (auto [task, args] : task_args) {
            for (uint32_t at : views(args)) {
                const Tensor t = read<Tensor>(at);
                require(t.ndims && t.ndims <= MAX_TENSOR_DIMS, "无效张量维度");
                auto *base = p.image.data() + at;
                std::fill(base + offsetof(Tensor, address_space) + sizeof(t.address_space),
                          base + offsetof(Tensor, shapes), 0);
                std::fill(base + offsetof(Tensor, shapes) + 4 * t.ndims,
                          base + offsetof(Tensor, extent_elem_cache), 0);
                std::fill(base + offsetof(Tensor, strides) + 4 * t.ndims, base + sizeof(Tensor), 0);
            }
        }
    }
};

std::map<uint32_t, std::string> function_names(const std::string &path) {
    std::ifstream file(path);
    require(file.good(), "无法打开业务函数清单");
    std::map<uint32_t, std::string> names;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line.front() == '#')
            continue;
        std::istringstream s(line);
        uint32_t id, impl;
        std::string role, name;
        require(bool(s >> id >> role >> impl >> name) && identifier(name) && names.emplace(id, name).second,
                "无效的业务函数清单");
    }
    return names;
}

std::string range_name(const Range &v, size_t index) {
    std::string lane = v.worker < 32 ? "Aic" + std::to_string(v.worker) : "Aiv" + std::to_string(v.worker - 32);
    return "k" + lane + "Range" + std::to_string(index);
}
void emit_workers(std::ostream &o, const Reader &r, const std::map<uint32_t, std::string> &names) {
    o << "// 每行依次为任务、block、逻辑角色、同步标志、等待数、会合偏移或协作分工、屏障编码。\n";
    o << "// 屏障编码的位 0–1 指定入口，位 2–3 指定完成，位 4 允许 AIC 在下次调用前接收放行。\n";
    for (size_t i = 0; i < r.ranges.size(); ++i) {
        auto &v = r.ranges[i];
        o << "constexpr Row " << range_name(v, i) << "[] = {\n";
        for (const auto &m : v.rows) {
            const auto role = m.row.flags & CALENDAR_EXEC_ROLE_MASK;
            o << "    {" << m.task << ", " << m.row.block_index << ", " << roles[role] << ", "
              << bits(m.row.flags & ~CALENDAR_EXEC_ROLE_MASK) << ", " << m.row.wait_count << ", "
              << m.join_or_assignment << ", " << (m.row.dispatch_and_barriers & ~CALENDAR_DISPATCH_OFFSET_MASK) << "},  // " << names.at(m.function) << '\n';
        }
        o << "};\n";
    }
}

void emit_bindings(std::ostream &o, const Reader &r) {
    const auto base = r.ctl.calendar_offset;
    std::set<size_t> special;
    std::map<size_t, uint32_t> wait_owners;
    const uint32_t binding = r.ranges.front().wire.binding_offset;
    for (const auto &run : r.ranges)
        require(run.wire.binding_offset == binding, "需要单图分发表");

    for (uint32_t i = 0; i < r.cal.notify_slots_count; ++i)
        special.insert(base + r.cal.notify_slots_offset + i * 8);
    o << "\n    // 分发项：任务、逻辑角色、日历位置、block "
         "数、函数编号、参数、完成槽、等待表和附加记录偏移。\n";
    for (auto &[key, d] : r.dispatches) {
        special.insert(base + d.relative + offsetof(CalendarDispatch, done_add_cmd));
        // 共享同一任务的不同逻辑角色读取同一个等待列表。
        if (d.wire.waits_offset) {
            require(d.wire.waits_offset <= d.wire.extra_offset &&
                        d.wire.extra_offset <= r.ctl.image_bytes - base,
                    "分发等待表偏移越界");
            auto begin = r.refs.lower_bound(base + binding + d.wire.waits_offset);
            auto end = r.refs.lower_bound(base + binding + d.wire.extra_offset);
            for (auto it = begin; it != end; ++it)
                wait_owners.emplace(it->first, key.first);
        }
        o << "    b.dispatch(" << key.first << ", " << roles[key.second] << ", " << d.relative << ", "
          << d.blocks << ", " << d.wire.kernel_entry - 1 << ", " << d.arguments << ", " << (d.slot == UINT32_MAX ? "UINT32_MAX" : std::to_string(d.slot)) << ", "
          << d.wire.waits_offset << ", " << d.wire.extra_offset << ", " << d.wire.prefetch_word << "ULL);\n";
    }
    o << "\n    // 依赖等待：日历位置、逻辑通知槽、生产者和计数目标。\n";
    uint32_t previous = UINT32_MAX - 1;
    for (auto [at, p] : r.refs) {
        if (p.kind != AddressKind::Notify || at < base || at >= r.ctl.image_bytes || special.count(at))
            continue;
        auto owner = wait_owners.find(at);
        uint32_t consumer = owner == wait_owners.end() ? UINT32_MAX : owner->second;
        if (consumer != previous) {
            if (consumer == UINT32_MAX)
                o << "    // 区间边界等待\n";
            else
                o << "    // t" << consumer << " 输入等待\n";
            previous = consumer;
        }
        auto target = r.read<CalendarWait>(at).target;
        const uint32_t lo = target, hi = target >> 32;
        if (p.offset == CALENDAR_WAIT_DEFER)
            o << "    b.completion_wait(" << at - base << ", " << p.index << ", " << hi << ", "
              << (lo & CALENDAR_COUNT_MASK) << ", " << (lo >> 24) << ");\n";
        else if (p.offset == CALENDAR_WAIT_FUSED_FANIN)
            o << "    b.fused_wait(" << at - base << ", " << p.index << ", " << hi << ", " << lo << ");\n";
        else {
            require(p.offset == CALENDAR_WAIT_NOTIFY && hi == 0, "未知的日历等待种类");
            o << "    b.notify_wait(" << at - base << ", " << p.index << ", " << lo << ");\n";
        }
    }
    for (auto &[at, e] : r.extras) {
        require(!e.shell_add_cmd && !e.predicate_address, "不支持有条件或嵌套的任务");
        require(!e.barrier_defer_wait_count && !e.barrier_defer_wait_offset && !e.may_defer,
                "不支持延迟完成的任务");
        o << "    b.extra(" << at << ", {" << e.task_id << ", " << e.local_task_id << ", " << e.shell_task_id
          << ", " << e.timing_slot << ", 0, 0});\n";
    }
    o << "\n    // 簇内会合：AIC、AIV0、AIV1 的到达序号及领队角色。\n";
    for (auto &[at, j] : r.joins) {
        require((j.leader_lane & ~CALENDAR_JOIN_RELEASE_ONLY) < 3, "未知的 MIX 领队角色");
        o << "    b.join(" << at << ", {" << list(j.arrive, 3) << ", " << roles[j.leader_lane & CALENDAR_JOIN_LANE_MASK]
          << ((j.leader_lane & CALENDAR_JOIN_RELEASE_ONLY) ? " | CALENDAR_JOIN_RELEASE_ONLY" : "") << "});\n";
    }
}

void emit_arguments(std::ostream &o, const Reader &r, const std::map<uint32_t, std::string> &names) {
    for (auto [task, args] : r.task_args) {
        const auto at = r.ctl.counters_offset + task * sizeof(PercounterCounter);
        auto c = r.read<PercounterCounter>(at);
        const auto field = at + offsetof(PercounterCounter, completion_notify_address);
        const uint32_t slot = r.refs.count(field) ? r.ref(field, AddressKind::Notify).index : UINT32_MAX;
        std::string label;
        for (auto id : c.function_addresses)
            if (id) {
                label = names.at(id - 1);
                break;
            }
        o << "\n    // t" << task << " " << label << "：完成计数、核入口、张量视图和实参。\n";
        o << "    b.counter(" << task << ", " << (slot == UINT32_MAX ? "UINT32_MAX" : std::to_string(slot)) << ", " << c.completion_notify_target << ", "
          << c.calendar_defer_bit << ", " << list(c.function_addresses, 3) << ", " << args << ", {"
          << c.prefetch.tensor_distance << ", " << c.prefetch.argument_bytes << ", " << c.prefetch.tensor_bytes
          << "});\n";
        auto views = r.views(args);
        for (auto offset : views) {
            auto t = r.read<Tensor>(offset);
            auto p = r.refs.at(offset);
            require(t.ndims && t.ndims <= MAX_TENSOR_DIMS &&
                        static_cast<unsigned>(t.dtype) < sizeof(types) / sizeof(*types),
                    "张量类型或维度无效");
            o << "    b.view(" << offset << ", ";
            if (p.kind == AddressKind::Input) {
                o << "input(" << r.p.inputs.at(p.index).name;
                if (p.offset)
                    o << ", " << p.offset;
                o << ")";
            } else {
                require(p.kind == AddressKind::Workspace, "非法张量地址来源");
                o << "workspace(" << p.offset << ")";
            }
            o << ", DataType::" << types[static_cast<unsigned>(t.dtype)] << ", " << t.buffer.size << ", "
              << t.start_offset << ", " << list(t.shapes, t.ndims) << ", " << list(t.strides, t.ndims)
              << ");\n";
        }
        std::vector<uint64_t> scalars;
        for (size_t i = views.size(); i < 48; ++i)
            scalars.push_back(r.read<uint64_t>(args + i * 8));
        while (!scalars.empty() && scalars.back() == 0)
            scalars.pop_back();
        o << "    b.arguments(" << args << ", " << list(views.data(), views.size()) << ", "
          << list(scalars.data(), scalars.size()) << ");\n";
    }
}

void emit(std::ostream &o, const Reader &r, const std::map<uint32_t, std::string> &names) {
    o << "// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0\n"
      << "// 由 tools/export_plan_cpp.sh 从训练结果生成，所有地址均为逻辑引用。\n"
      << "#include \"plan_builder.h\"\n\nnamespace lite {\nusing namespace plan;\nnamespace {\n"
      << "enum Input : uint32_t {\n";
    std::set<std::string> unique;
    for (const auto &t : r.p.inputs) {
        require(identifier(t.name) && unique.insert(t.name).second, "无效或重复的输入名称");
        o << "    " << t.name << ",\n";
    }
    o << "};\n\n";
    emit_workers(o, r, names);
    o << "}  // namespace\n\nModelPlan make_c2a_128k_plan() {\n    PercounterControl control{};\n";
#define CONTROL(x)                                                                                             \
    if (r.ctl.x)                                                                                               \
    o << "    control." #x " = " << r.ctl.x << ";\n"
    CONTROL(task_count);
    CONTROL(sink_count);
    CONTROL(sinks_offset);
    CONTROL(mix_task_count);
    for (unsigned i = 0; i < 3; ++i)
        if (r.ctl.max_sync_blocks[i])
            o << "    control.max_sync_blocks[" << i << "] = " << r.ctl.max_sync_blocks[i] << ";\n";
    CONTROL(table_task_count);
    CONTROL(requires_mix_init);
    CONTROL(counters_offset);
    CONTROL(cluster_count);
    CONTROL(aiv_per_cluster);
    CONTROL(graph_storage_count);
    CONTROL(calendar_offset);
    CONTROL(image_bytes);
    CONTROL(async_groups_offset);
    CONTROL(async_entries_offset);
    CONTROL(sdma_guards_offset);
    CONTROL(async_run_epoch);
    CONTROL(async_completions_offset);
    CONTROL(async_completion_capacity);
    CONTROL(scheduler_timeout_cycles);
#undef CONTROL
    o << "    CalendarRangeHeader calendar{};\n";
#define HEADER(x) o << "    calendar." #x " = " << r.cal.x << ";\n"
    HEADER(worker_count);
    HEADER(worker_index_offset);
    HEADER(range_offset);
    HEADER(range_count);
    HEADER(notify_slots_offset);
    HEADER(notify_slots_count);
    HEADER(barrier_kinds_offset);
    HEADER(barrier_count);
#undef HEADER
    o << "    Builder b(" << r.p.image.size() << ", " << r.p.workspace_bytes << ", " << r.p.stats << ", "
      << r.p.error << ", " << r.p.members << ", control, calendar);\n    b.model.inputs = {\n";
    for (auto &t : r.p.inputs)
        o << "        {\"" << t.name << "\", " << t.bytes << ", " << t.writable << ", " << t.dynamic << "},\n";
    o << "    };\n";
    for (size_t i = 0; i < r.ctl.sink_count; ++i) {
        size_t at = r.ctl.sinks_offset + 8 * i;
        o << "    b.put(" << at << ", uint64_t{" << r.read<uint64_t>(at) << "});  // 汇点任务\n";
    }
    for (uint32_t i = 0; i < r.cal.barrier_count; ++i) {
        const auto offset = r.cal.barrier_kinds_offset + i * sizeof(CalendarBarrierKind);
        o << "    b.put(" << r.ctl.calendar_offset + offset << ", CalendarBarrierKind::"
          << std::array<const char *, 6>{"None","Cube","Vector","Mix","CubeToMix","VectorToMix"}.at(
                 static_cast<unsigned>(r.calendar<CalendarBarrierKind>(offset))) << ");\n";
    }
    emit_arguments(o, r, names);
    emit_bindings(o, r);
    o << "\n    // 核区间：行表、分发表、入口等待、序号基数、出口等待。行数由成员表推导。\n";
    for (size_t i = 0; i < r.ranges.size(); ++i) {
        auto &run = r.ranges[i];
        auto &g = run.wire;
        require(!g.tail_add_cmd && !g.pmu_offset, "不支持的区间尾通知或 PMU 记录");
        o << "    b.range(" << run.worker << ", {" << g.rows_offset << ", 0, " << g.binding_offset << ", "
          << g.entry_wait_offset << ", " << g.entry_wait_count << ", " << g.sequence_base << ", 0, "
          << g.exit_wait_offset << ", " << g.exit_wait_count << ", " << g.graph_shell_id << "u, "
          << g.phase_row_offset << ", 0, " << g.flags << "}, " << range_name(run, i) << ");\n";
    }
    o << "    return b.finish();\n}\n}  // namespace lite\n";
}
#ifdef LITE_VERIFY_PLAN
void verify(Reader &r) {
    auto a = make_c2a_128k_plan();
    r.clear_unused_bytes();
    auto &p = r.p;
    require(std::tie(a.workspace_bytes, a.stats, a.error, a.members, a.slots) ==
                    std::tie(p.workspace_bytes, p.stats, p.error, p.members, p.slots) &&
                p.inputs.size() == a.inputs.size() && p.image.size() == a.image.size(),
            "模型头不一致");
    for (size_t i = 0; i < p.inputs.size(); ++i) {
        const auto &s = p.inputs[i], &t = a.inputs[i];
        require(!std::strcmp(s.name, t.name) &&
                    std::tie(s.bytes, s.writable, s.dynamic) == std::tie(t.bytes, t.writable, t.dynamic),
                "输入 ABI 不匹配");
    }
    require(a.patches.size() == r.refs.size(), "地址绑定数量不一致");
    for (auto q : a.patches) {
        auto v = r.ref(q.field, q.kind);
        require(v.index == q.index && v.offset == q.offset, "地址绑定不一致");
        r.refs.erase(q.field);
    }
    auto bad = std::mismatch(a.image.begin(), a.image.end(), p.image.begin()).first;
    if (bad != a.image.end())
        throw std::runtime_error("设备镜像字段不一致，工作区字节偏移 " + std::to_string(bad - a.image.begin()));
    std::cout << "已核对 " << a.members << " 个成员、" << a.patches.size() << " 个地址绑定和全部有效设备字段\n";
}
#endif
} // namespace
int main(int argc, char **argv) {
    try {
#ifdef LITE_VERIFY_PLAN
        require(argc == 2, "用法：校验器 模型包");
        Reader reader(argv[1]);
        verify(reader);
#else
        require(argc == 4, "用法：导出器 模型包 业务函数清单 输出.cpp");
        Reader reader(argv[1]);
        std::ofstream out(argv[3]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        emit(out, reader, function_names(argv[2]));
        out.close();
#endif
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
