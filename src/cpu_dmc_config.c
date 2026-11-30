// SPDX-License-Identifier: GPL-2.0-only
//ROCK 5B+ / Rockchip Linux 6.1 experiment module. (수동 적재 버전)

/*
 * ALVIS를 실행하기 "전에" 직접 적재한다. PID 입력은 없다.
 *      sudo insmod cpu_dmc_config.ko                  # 이름이 alvis인 프로그램을 기다림
 *      sudo insmod cpu_dmc_config.ko target_name=foo  # 다른 이름
 *      (ALVIS 실행)
 *      sudo rmmod cpu_dmc_config
 *
 * 로드하는 순간 CPU·DMC 최소 주파수를 고정하고, exec 트레이스포인트(sched_process_exec)에
 * 감시 함수를 등록한다. 이후 실행되는 프로그램의 이름(/proc/<PID>/comm)이 target_name이면
 * 그 프로세스와 이후 생기는 스레드·자식 프로세스를 CPU 4-7로 제한한다.
 * 잡은 PID는 /sys/module/cpu_dmc_config/parameters/found_pid 에서 확인.
 * 언로드하면 모듈이 바꾼 CPU 범위와 주파수 요청만 원래대로 되돌린다.
 */

#define pr_fmt(fmt) KBUILD_MODNAME ": " fmt
#include <linux/module.h>
#include <linux/init.h>
#include <linux/binfmts.h>
#include <linux/cpu.h>
#include <linux/cpufreq.h>
#include <linux/cpumask.h>
#include <linux/devfreq.h>
#include <linux/device.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/pm_qos.h>
#include <linux/sched.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include <linux/tracepoint.h>
#include <linux/workqueue.h>
#include "cpu_dmc_clocks.h"

// 기다릴 프로그램 이름. /proc/<PID>/comm 과 같은 값 (실행 파일 이름, 최대 15글자)
static char target_name[TASK_COMM_LEN] = "alvis";
module_param_string(target_name, target_name, sizeof(target_name), 0444);
MODULE_PARM_DESC(target_name, "Program name as in /proc/PID/comm (default alvis)");

// 마지막으로 CPU 4-7을 적용한 PID (확인용, 0이면 아직 없음)
static int found_pid;
module_param(found_pid, int, 0444);
MODULE_PARM_DESC(found_pid, "Read-only: last PID limited to CPUs 4-7 (0 = none yet)");

#define MAX_SCOPE_TASKS 4096
// 로드해 둔 동안 잡을 수 있는 대상 프로세스 수 (ALVIS를 다시 실행하는 경우 대비)
#define MAX_TARGETS 8
// 적용 중에 스레드가 새로 생기는 경우를 위해 바뀐 task가 없을 때까지 반복하는 최대 횟수
#define MAX_PASSES 10

// 대상 프로세스 하나에 대한 기록
struct target {
	struct task_struct *task;	// NULL이면 빈 칸
	struct work_struct work;	// CPU 제한을 적용하는 작업
	struct cpumask original;	// 적용 전 CPU 범위 (언로드 때 되돌릴 값)
	bool applied;
};

static struct cpu_dmc_clocks clocks;
static struct target targets[MAX_TARGETS];
static DEFINE_SPINLOCK(targets_lock);  // 트레이스포인트 ↔ 언로드 사이에서 targets 칸 보호
static DEFINE_MUTEX(affinity_lock);    // task_snapshot, scratch_mask 보호
static bool unloading;
static struct tracepoint *exec_tp;
static bool probe_registered;
static struct task_struct **task_snapshot;
static bool snapshot_overflow;
static cpumask_var_t allowed_mask, scratch_mask;

static void read_mask(struct task_struct *task, struct cpumask *mask)
{
	unsigned long flags;

	raw_spin_lock_irqsave(&task->pi_lock, flags);
	cpumask_copy(mask, &task->cpus_mask);
	raw_spin_unlock_irqrestore(&task->pi_lock, flags);
}

/*
 * t가 관리하는 task인지 판단. Caller holds rcu_read_lock().
 * 대상 프로세스의 스레드, 또는 대상 프로세스가 만든 자식·자손 프로세스
 */
static bool in_scope(struct task_struct *task, const struct target *t)
{
	struct task_struct *p;

	// 부모를 따라 올라가다 대상 프로세스를 만나면 관리 대상 (init에서 멈춤)
	for (p = task; p->pid > 1; p = rcu_dereference(p->real_parent))
		if (p->group_leader == t->task)
			return true;
	return false;
}

/* Returns referenced tasks; never sleeps while holding RCU. Caller holds affinity_lock. */
static unsigned int snapshot_scope(const struct target *t)
{
	struct task_struct *group, *task;
	unsigned int n = 0;

	snapshot_overflow = false;
	rcu_read_lock();
	for_each_process_thread(group, task) {
		if (READ_ONCE(task->exit_state) || !in_scope(task, t))
			continue;
		if (n == MAX_SCOPE_TASKS) {
			snapshot_overflow = true;
			continue;
		}
		get_task_struct(task);
		task_snapshot[n++] = task;
	}
	rcu_read_unlock();
	if (snapshot_overflow)
		pr_err("Target has more than %d tasks; only the first %d are handled\n",
		       MAX_SCOPE_TASKS, MAX_SCOPE_TASKS);
	return n;
}

/*
 * t가 관리하는 task 중 CPU 범위가 from인 것을 to로 바꾼다. Caller holds affinity_lock.
 * 그 사이 새로 생긴 스레드는 바뀌기 전 범위를 물려받을 수 있으므로
 * 더 바꿀 task가 없을 때까지 반복한다.
 * strict(적용할 때): from도 to도 아닌 task가 있으면 거부
 * !strict(되돌릴 때): 다른 곳에서 바꾼 범위는 그대로 두고 경고만 출력
 */
static int move_scope(const struct target *t, const struct cpumask *from,
		      const struct cpumask *to, bool strict)
{
	unsigned int pass, i, n, moved, total = 0;
	int ret = 0, err;

	for (pass = 0; pass < MAX_PASSES; pass++) {
		n = snapshot_scope(t);
		moved = 0;
		for (i = 0; i < n; i++) {
			struct task_struct *task = task_snapshot[i];

			if (ret || READ_ONCE(task->exit_state))
				goto put_task;
			read_mask(task, scratch_mask);
			if (cpumask_equal(scratch_mask, to))
				goto put_task;
			if (!cpumask_equal(scratch_mask, from)) {
				/* Preserve explicit changes made by the application/operator. */
				if (strict) {
					pr_err("PID %d has affinity %*pbl, not %*pbl; refusing\n",
					       task_pid_nr(task), cpumask_pr_args(scratch_mask),
					       cpumask_pr_args(from));
					ret = -EINVAL;
				} else if (pass == 0) {
					pr_warn("PID %d affinity changed elsewhere (%*pbl); left unchanged\n",
						task_pid_nr(task), cpumask_pr_args(scratch_mask));
				}
				goto put_task;
			}
			// 이 task가 실행할 수 있는 CPU 목록을 to로 바꿈
			err = set_cpus_allowed_ptr(task, to);
			if (!err) {
				moved++;
			} else if (!(READ_ONCE(task->flags) & PF_EXITING)) {
				pr_err("PID %d affinity change failed: %d\n", task_pid_nr(task), err);
				if (strict)
					ret = err;
			}
put_task:
			put_task_struct(task);
			task_snapshot[i] = NULL;
		}
		total += moved;
		if (ret)
			return ret;
		if (strict && snapshot_overflow)
			return -E2BIG;
		if (!moved) {
			pr_info("Set affinity %*pbl on %u task(s) of PID %d\n",
				cpumask_pr_args(to), total, task_pid_nr(t->task));
			return 0;
		}
	}
	pr_err("Tasks kept appearing after %d passes\n", MAX_PASSES);
	return -EAGAIN;
}

// 작업 큐에서 실행: 잡은 프로세스에 CPU 4-7 적용 (여기서는 sleep 가능)
static void apply_work_fn(struct work_struct *work)
{
	struct target *t = container_of(work, struct target, work);
	int ret = 0;

	mutex_lock(&affinity_lock);
	// 원래 CPU 범위를 저장하고 4-7로 좁힐 수 있는지 확인
	read_mask(t->task, &t->original);
	/* Only narrow an already permitted mask; never bypass an initial cpuset. */
	if (!cpumask_subset(allowed_mask, &t->original) ||
	    !cpumask_subset(allowed_mask, cpu_active_mask)) {
		pr_err("PID %d: CPUs 4-7 are not in its allowed set %*pbl\n",
		       task_pid_nr(t->task), cpumask_pr_args(&t->original));
		ret = -EINVAL;
	}
	if (!ret) {
		t->applied = true;
		ret = move_scope(t, &t->original, allowed_mask, true);
		if (ret) {
			// 일부만 적용된 경우 이 대상에 적용한 부분을 되돌림
			move_scope(t, allowed_mask, &t->original, false);
			t->applied = false;
		}
	}
	if (!ret) {
		WRITE_ONCE(found_pid, task_pid_nr(t->task));
		pr_info("Applied affinity 4-7 to '%s' PID %d; its new threads/children inherit it\n",
			target_name, task_pid_nr(t->task));
	} else {
		pr_err("'%s' PID %d runs WITHOUT the CPU 4-7 limit (error %d)\n",
		       target_name, task_pid_nr(t->task), ret);
	}
	mutex_unlock(&affinity_lock);
}

/*
 * sched_process_exec 트레이스포인트. exec가 끝나 comm이 새 이름으로 바뀐 직후 호출된다.
 * 선점이 꺼진 상태라 sleep할 수 없으므로 대상만 기록하고 적용은 작업 큐에 넘긴다.
 * 이 시점의 프로세스는 스레드가 하나뿐이다.
 */
static void exec_probe(void *data, struct task_struct *p, pid_t old_pid,
		       struct linux_binprm *bprm)
{
	char comm[TASK_COMM_LEN];
	unsigned long flags;
	unsigned int i, slot = MAX_TARGETS;

	if (p->flags & PF_KTHREAD)
		return;
	get_task_comm(comm, p);
	if (strcmp(comm, target_name))
		return;

	spin_lock_irqsave(&targets_lock, flags);
	if (!unloading) {
		for (i = 0; i < MAX_TARGETS; i++) {
			if (targets[i].task == p) {	// 같은 프로세스가 다시 exec한 경우
				slot = MAX_TARGETS + 1;
				break;
			}
			if (!targets[i].task && slot == MAX_TARGETS)
				slot = i;
		}
		if (slot < MAX_TARGETS) {
			get_task_struct(p);
			targets[slot].task = p;
			queue_work(system_highpri_wq, &targets[slot].work);
		}
	}
	spin_unlock_irqrestore(&targets_lock, flags);
	if (slot == MAX_TARGETS && !READ_ONCE(unloading))
		pr_err_ratelimited("More than %d '%s' processes; PID %d not limited\n",
				   MAX_TARGETS, target_name, task_pid_nr(p));
}

static void find_exec_tp(struct tracepoint *tp, void *priv)
{
	if (!strcmp(tp->name, "sched_process_exec"))
		*(struct tracepoint **)priv = tp;
}

// 로드 시점에 이미 실행 중인(감시가 잡지 못한) 같은 이름의 프로세스가 있는지 확인
static int check_not_running(void)
{
	struct task_struct *p;
	char comm[TASK_COMM_LEN];
	unsigned long flags;
	unsigned int i;
	int ret = 0;
	bool caught;

	rcu_read_lock();
	for_each_process(p) {
		if ((p->flags & PF_KTHREAD) || READ_ONCE(p->exit_state))
			continue;
		get_task_comm(comm, p);
		if (strcmp(comm, target_name))
			continue;
		caught = false;
		spin_lock_irqsave(&targets_lock, flags);
		for (i = 0; i < MAX_TARGETS; i++)
			if (targets[i].task == p)
				caught = true;
		spin_unlock_irqrestore(&targets_lock, flags);
		if (!caught) {
			pr_err("'%s' is already running as PID %d; load the module BEFORE starting it\n",
			       target_name, task_pid_nr(p));
			ret = -EBUSY;
		}
	}
	rcu_read_unlock();
	return ret;
}

static int start_watching(void)
{
	int ret;

	if (!target_name[0])
		return -EINVAL;
	for_each_kernel_tracepoint(find_exec_tp, &exec_tp);
	if (!exec_tp) {
		pr_err("sched_process_exec tracepoint not found (CONFIG_TRACEPOINTS?)\n");
		return -ENOSYS;
	}
	ret = tracepoint_probe_register(exec_tp, exec_probe, NULL);
	if (ret)
		return ret;
	probe_registered = true;
	// 감시를 켠 뒤에 확인해야 그 사이 시작한 프로세스를 놓치지 않음
	return check_not_running();
}

// 감시를 멈추고, 아직 실행되지 않은 적용 작업을 취소
static void stop_watching(void)
{
	unsigned long flags;
	unsigned int i;

	spin_lock_irqsave(&targets_lock, flags);
	unloading = true;
	spin_unlock_irqrestore(&targets_lock, flags);
	if (probe_registered) {
		tracepoint_probe_unregister(exec_tp, exec_probe, NULL);
		tracepoint_synchronize_unregister();
		probe_registered = false;
	}
	for (i = 0; i < MAX_TARGETS; i++)
		cancel_work_sync(&targets[i].work);
}

//실행 코어 복원: 모듈이 4-7로 바꾼 task만 원래 범위로 되돌림
static void restore_all(void)
{
	int i, ret;

	mutex_lock(&affinity_lock);
	for (i = MAX_TARGETS - 1; i >= 0; i--) {
		struct target *t = &targets[i];

		if (!t->task || !t->applied)
			continue;
		ret = move_scope(t, allowed_mask, &t->original, false);
		if (ret)
			pr_err("PID %d affinity restoration incomplete (error %d)\n",
			       task_pid_nr(t->task), ret);
		t->applied = false;
	}
	mutex_unlock(&affinity_lock);
}

//사용한 메모리, 참조 정리
static void free_state(void)
{
	unsigned int i;

	for (i = 0; i < MAX_TARGETS; i++) {
		if (targets[i].task)
			put_task_struct(targets[i].task);
		targets[i].task = NULL;
	}
	kfree(task_snapshot);
	free_cpumask_var(scratch_mask);
	free_cpumask_var(allowed_mask);
}

//모듈 로드 시 실제로 적용되는 부분
static int __init cpu_dmc_config_init(void)
{
	unsigned int i;
	int ret;

	found_pid = 0;
	for (i = 0; i < MAX_TARGETS; i++)
		INIT_WORK(&targets[i].work, apply_work_fn);

	//RK3588보드인지 검사
	if (!of_machine_is_compatible("rockchip,rk3588"))
		return -ENODEV;

	//cpu 마스크와 작업 목록을 저장할 메모리 할당
	if (!zalloc_cpumask_var(&allowed_mask, GFP_KERNEL) ||
	    !zalloc_cpumask_var(&scratch_mask, GFP_KERNEL)) {
		ret = -ENOMEM;
		goto fail;
	}
	task_snapshot = kcalloc(MAX_SCOPE_TASKS, sizeof(*task_snapshot), GFP_KERNEL);
	if (!task_snapshot) {
		ret = -ENOMEM;
		goto fail;
	}
	//4-7을 CPU 마스크로 변환
	ret = cpulist_parse("4-7", allowed_mask);
	if (ret)
		goto fail;

	//주파수 설정 (ALVIS가 시작하기 전부터 고정)
	ret = cpu_dmc_clocks_add(&clocks);
	if (ret)
		goto fail;
	//exec 감시 시작
	ret = start_watching();
	if (ret)
		goto fail;
	pr_info("Clocks fixed; waiting for '%s' to start (CPU 4-7 applied at exec). Governors and user limits unchanged.\n",
		target_name);
	return 0;
fail:
	stop_watching();
	restore_all();
	cpu_dmc_clocks_remove(&clocks);
	free_state();
	found_pid = 0;
	pr_err("Load aborted; module-owned restrictions rolled back (error %d)\n", ret);
	return ret;
}

static void __exit cpu_dmc_config_exit(void)
{
	// 감시 중지 → 코어 제한 복원 → 주파수 요청 해제
	stop_watching();
	restore_all();
	cpu_dmc_clocks_remove(&clocks);
	free_state();
	pr_info("Module-owned frequency requests removed; see earlier messages for affinity restoration status\n");
}

module_init(cpu_dmc_config_init);
module_exit(cpu_dmc_config_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("RK3588 experiment CPU/DMC minimum-frequency and CPU 4-7 affinity for a program started after loading (by name)");
