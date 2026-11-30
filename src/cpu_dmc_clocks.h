// 소스코드는 GNU GPL 버전 2 라이선스를 적용
/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef CPU_DMC_CLOCKS_H //ifndef부터 endif까지 하나의 조건부 블럭 (CPU_DMC_CLOCKS_H가 정의되어 있지 않을때만 처리)
#define CPU_DMC_CLOCKS_H

#include <linux/cpufreq.h>
#include <linux/devfreq.h>
#include <linux/device.h>
#include <linux/of.h>
#include <linux/pm_qos.h>


#define CPU4_KHZ 2304000
#define CPU6_KHZ 2304000
#define DMC_KHZ  2400000
#define DMC_HZ   2400000000UL


struct cpu_dmc_clocks {
	struct cpufreq_policy *policies[2]; 
	struct freq_qos_request cpu_requests[2]; 
	struct devfreq *dmc; 
	struct device *dmc_parent;
	struct dev_pm_qos_request dmc_request; 
};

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
			cpufreq_cpu_put(state->policies[i]);
			state->policies[i] = NULL;
		}
	}
	if (state->dmc_parent) {
		put_device(state->dmc_parent);
		state->dmc_parent = NULL;
	}
	if (state->dmc) {
		put_device(&state->dmc->dev);
		state->dmc = NULL;
	}
}



static int cpu_dmc_clocks_add(struct cpu_dmc_clocks *state)
{
	const unsigned int cpus[] = { 4, 6 };
	const s32 khz[] = { CPU4_KHZ, CPU6_KHZ };
	struct device_node *node;
	struct devfreq *found;
	unsigned long highest = 0;
	unsigned int i;
	int ret;


	if (!of_machine_is_compatible("rockchip,rk3588"))
		return -ENODEV;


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

		ret = freq_qos_add_request(&state->policies[i]->constraints,
					 &state->cpu_requests[i], FREQ_QOS_MIN, khz[i]);
		if (ret < 0)
			goto fail;
		pr_info("CPU%u policy minimum request: %d kHz\n", cpus[i], khz[i]);
	}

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
	
	ret = dev_pm_qos_add_request(state->dmc_parent, &state->dmc_request,
				     DEV_PM_QOS_MIN_FREQUENCY, DMC_KHZ);
	if (ret < 0)
		goto fail;
	pr_info("DMC minimum request: %d kHz\n", DMC_KHZ);
	return 0;


fail:
	cpu_dmc_clocks_remove(state);
	return ret;
}
#endif
