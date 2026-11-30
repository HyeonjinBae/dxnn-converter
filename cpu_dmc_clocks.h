// 소스코드는 GNU GPL 버전 2 라이선스를 적용
/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef CPU_DMC_CLOCKS_H //ifndef부터 endif까지 하나의 조건부 블럭 (CPU_DMC_CLOCKS_H가 정의되어 있지 않을때만 처리)
#define CPU_DMC_CLOCKS_H

#include <linux/cpufreq.h>
#include <linux/devfreq.h>
#include <linux/device.h>
#include <linux/of.h>
#include <linux/pm_qos.h>

// 설정하고자 하는 최소 주파수값
// DMC 값이 두 개 있는 이유는 QoS 요청에서는 kHz를 사용하고 devfreq 주파수 표에서는 Hz를 사용하기 때문
#define CPU4_KHZ 2304000
#define CPU6_KHZ 2304000
#define DMC_KHZ  2400000
#define DMC_HZ   2400000000UL

// 적용한 설정과 사용중인 커널 객체를 기억하는 공간
struct cpu_dmc_clocks {
	struct cpufreq_policy *policies[2]; //cpu4-5, 6-7의 주파수 정책 객체
	struct freq_qos_request cpu_requests[2]; //각 정책에 추가한 최소 주파수 요청
	struct devfreq *dmc; //dmc의 devfreq 관리 객체
	struct device *dmc_parent;//dmc QoS 요청을 등록할 장치 객체
	struct dev_pm_qos_request dmc_request; //dmc에 추가한 최소 주파수 요청
};
//cpu_requests, dmc_request를 저장해둬야 나중에 추가했던 요청을 정확하게 제거할 수 있음

//추가한 설정을 해제하고 정리하는 함수
// 모듈이 추가했던 DMC 최소 주파수 조건을 해제하고 CPU 6-7, 4-5순서로 주파수 조건을 해제
static void cpu_dmc_clocks_remove(struct cpu_dmc_clocks *state)
{
	int i, ret;

	if (dev_pm_qos_request_active(&state->dmc_request)) {
		ret = dev_pm_qos_remove_request(&state->dmc_request);
		if (ret < 0)
			pr_err("DMC QoS removal returned %d\n", ret);
	}
	for (i = 1; i >= 0; i--) {
		if (freq_qos_request_active(&state->cpu_requests[i])) {
			ret = freq_qos_remove_request(&state->cpu_requests[i]);
			if (ret < 0)
				pr_err("CPU QoS removal returned %d\n", ret);
		}
		if (state->policies[i]) {
			//가져왔던 CPU 정책 객체의 참조 반환
			cpufreq_cpu_put(state->policies[i]);
			state->policies[i] = NULL;
		}
	}
	if (state->dmc_parent) {
		// 사용하던 DMC 장치 객체의 참조 반환
		put_device(state->dmc_parent);
		state->dmc_parent = NULL;
	}
	// 해당 객체를 더이상 보유하지 않는다는 표시
	if (state->dmc) {
		put_device(&state->dmc->dev);
		state->dmc = NULL;
	}
}


// 주파수 조건을 적용하는 함수
static int cpu_dmc_clocks_add(struct cpu_dmc_clocks *state)
{
	const unsigned int cpus[] = { 4, 6 };
	const s32 khz[] = { CPU4_KHZ, CPU6_KHZ };
	struct device_node *node;
	struct devfreq *found;
	unsigned long highest = 0;
	unsigned int i;
	int ret;

	//RK3588보드인지 확인
	if (!of_machine_is_compatible("rockchip,rk3588"))
		return -ENODEV;

	//cpu 주파수 정책 가져오기
	for (i = 0; i < ARRAY_SIZE(cpus); i++) {
		state->policies[i] = cpufreq_cpu_get(cpus[i]);
		if (!state->policies[i]) {
			ret = -ENODEV;
			goto fail;
		}
		if ((i && state->policies[i] == state->policies[0]) ||
		    cpumask_weight(state->policies[i]->related_cpus) != 2 ||
		    !cpumask_test_cpu(cpus[i], state->policies[i]->related_cpus) ||
		    !cpumask_test_cpu(cpus[i] + 1, state->policies[i]->related_cpus) ||
		    state->policies[i]->cpuinfo.max_freq != khz[i] ||
		    READ_ONCE(state->policies[i]->max) < khz[i]) {
			pr_err("CPU%u topology/maximum does not match this board\n", cpus[i]);
			ret = -EINVAL;
			goto fail;
		}
		// cpu 최소 주파수 요청 추가
		// 커널에 cpu 정책의 최소 주파수를 목표값이상으로 유지하도록 요청
		ret = freq_qos_add_request(&state->policies[i]->constraints,
					 &state->cpu_requests[i], FREQ_QOS_MIN, khz[i]);
		if (ret < 0)
			goto fail;
		pr_info("CPU%u policy minimum request: %d kHz\n", cpus[i], khz[i]);
	}

	// DMC 장치를 찾고 지원 주파수 확인
	node = of_find_compatible_node(NULL, NULL, "rockchip,rk3588-dmc");
	if (!node) {
		ret = -ENODEV;
		goto fail;
	}
	found = devfreq_get_devfreq_by_node(node);
	of_node_put(node);
	if (IS_ERR(found)) {
		ret = PTR_ERR(found);
		goto fail;
	}
	get_device(&found->dev);
	state->dmc = found;
	state->dmc_parent = get_device(found->dev.parent);
	if (!state->dmc_parent) {
		ret = -ENODEV;
		goto fail;
	}
	mutex_lock(&found->lock);
	for (i = 0; found->freq_table && i < found->max_state; i++)
		highest = max(highest, found->freq_table[i]);
	ret = (highest == DMC_HZ && found->scaling_max_freq >= DMC_HZ) ? 0 : -EINVAL;
	mutex_unlock(&found->lock);
	if (ret) {
		pr_err("DMC frequency table/OPP maximum does not permit 2.4 GHz\n");
		goto fail;
	}
	/* DEV_PM_QOS uses kHz; devfreq sysfs uses Hz. Effective limits are
	 * verified by the launcher after the asynchronous CPUFreq update.
	 */
	// 최소 주파수 요청 추가
	ret = dev_pm_qos_add_request(state->dmc_parent, &state->dmc_request,
				     DEV_PM_QOS_MIN_FREQUENCY, DMC_KHZ);
	if (ret < 0)
		goto fail;
	pr_info("DMC minimum request: %d kHz\n", DMC_KHZ);
	return 0;

// 중간에 실패할 경우 적용한 내용을 되돌리는 경로
fail:
	cpu_dmc_clocks_remove(state);
	return ret;
}
#endif
