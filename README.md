# cpu_dmc_config — 수동 적재 버전

ROCK 5B+ (RK3588) 실험용 커널 모듈입니다. **ALVIS를 실행하기 전에 직접 `insmod`** 해 두면, 모듈이 이름이 `alvis`인 프로그램이 실행되는 순간 찾아서 적용합니다. PID는 입력하지 않습니다.

- CPU 4–7과 DMC의 **최소 주파수를 최대 주파수까지 올려 고정** (적재하는 순간부터)
- 이름이 `alvis`인 프로그램과 그 스레드·자식 프로세스를 **CPU 4–7에서만 실행**되도록 제한 (실행되는 순간)

## 파일

| 파일 | 역할 |
|---|---|
| `cpu_dmc_clocks.h` | 보드 확인, CPU·DMC 최소 주파수 요청의 등록과 해제 |
| `cpu_dmc_config.c` | 주파수 고정 + 이름으로 대상 프로그램을 잡아 CPU 4–7 제한 |
| `config_by_name.sh` | 적재(`on`) · 상태 확인(`status`) · 해제(`off`) · 한 번에 실행(`run -- 명령`) |
| `Makefile` | `cpu_dmc_config.ko` 빌드 |

## 실행 환경과 기기별 값

- 보드: ROCK 5B+ / RK3588 (CPU 4–7: Cortex-A76)
- OS: Debian GNU/Linux 12 (bookworm), aarch64
- 커널: `6.1.84-8-rk2410`

RK3588은 칩마다 허용 최대 클럭이 다를 수 있습니다. 모듈은 기기 최대 주파수가 설정값과 정확히 같은지 확인하고, 다르면 적재를 거부합니다.

| 대상 | altech | oslab |
|---|---|---|
| CPU 4–5 (policy4) | 2,304,000 kHz | 2,256,000 kHz |
| CPU 6–7 (policy6) | 2,304,000 kHz | 2,304,000 kHz |
| DMC | 2.4 GHz | 2.4 GHz |

값이 다르면 아래를 같은 값으로 맞춘 뒤 `make`를 다시 합니다.

- `cpu_dmc_clocks.h`: `CPU4_KHZ`, `CPU6_KHZ` (DMC가 다르면 `DMC_KHZ`, `DMC_HZ`)
- `config_by_name.sh`: `expected=(policy4 policy6 DMC_Hz)`

이 버전은 커널의 `sched_process_exec` 트레이스포인트를 사용합니다. 있는지 먼저 확인하세요.

```bash
ls /sys/kernel/tracing/events/sched/sched_process_exec   # 없으면 CONFIG_TRACEPOINTS 확인
```

## 빌드

```bash
make
/sbin/modinfo -F vermagic cpu_dmc_config.ko   # 실행 중인 커널 버전과 같은지
```

## 사용법

```bash
bash config_by_name.sh on        # ① 적재 + 클럭 확인 (alvis가 이미 실행 중이면 거부)
bash src/run.sh ...              # ② ALVIS를 평소대로 실행 → 실행되는 순간 CPU 4-7 적용
bash config_by_name.sh status    # ③ 잡은 PID와 스레드별 CPU 범위 확인 (모두 4-7 이어야 함)
# 실험
bash config_by_name.sh off       # ④ 해제 + 최소 주파수 복원 확인
```

한 줄로 실행할 수도 있습니다(명령이 끝나면 자동으로 해제).

```bash
bash config_by_name.sh run -- bash src/run.sh ...
```

스크립트 없이 직접 해도 됩니다.

```bash
sudo insmod cpu_dmc_config.ko                    # 기본 이름 alvis
sudo insmod cpu_dmc_config.ko target_name=other  # 다른 이름 (실행 파일 이름 기준, 최대 15글자)
# ALVIS 실행
cat /sys/module/cpu_dmc_config/parameters/found_pid   # 모듈이 잡은 PID
grep Cpus_allowed_list /proc/$(pgrep -x alvis)/task/*/status
sudo rmmod cpu_dmc_config
```

동작 확인용 짧은 테스트(실행 파일을 `alvis`라는 이름으로 복사해서 실행):

```bash
cp /bin/sleep /tmp/alvis
bash config_by_name.sh run -- bash -c '/tmp/alvis 5 & sleep 1; grep Cpus_allowed_list /proc/$!/status; wait'
dmesg | tail          # "Applied affinity 4-7 to 'alvis' PID ..."
```

## 모듈 동작

- 적재: CPU policy4·policy6에 `freq_qos_add_request(FREQ_QOS_MIN)`, DMC 부모 장치에 `dev_pm_qos_add_request(DEV_PM_QOS_MIN_FREQUENCY)`를 등록하고, `sched_process_exec` 트레이스포인트에 감시 함수를 등록. 이름이 `target_name`인 프로세스가 이미 실행 중이면 적재 거부
- 대상 찾기: exec가 끝나 `comm`이 새 이름으로 바뀐 직후 트레이스포인트가 호출되므로, 이때 `comm == target_name`이면 대상으로 기록. 트레이스포인트 안에서는 sleep할 수 없어서 실제 적용은 작업 큐(`system_highpri_wq`)에서 곧바로 `set_cpus_allowed_ptr()`로 수행
- 대상 범위: 그 프로세스의 모든 스레드 + 그 프로세스가 만든 자식·자손 프로세스. 작업 큐가 적용하기 전 짧은 사이에 생긴 스레드도 잡도록, 바꿀 스레드가 없을 때까지 최대 10번 반복
- 적재해 둔 동안 여러 번 실행해도(ALVIS 재시작) 최대 8개 프로세스까지 각각 적용
- 조건: CPU 4–7이 그 프로세스의 원래 허용 범위 안에 있어야 함
- 잡은 PID: `/sys/module/cpu_dmc_config/parameters/found_pid` (마지막으로 적용한 PID, 0이면 아직 없음)
- 해제: 감시를 멈추고, 모듈이 4–7로 바꾼 task만 원래 범위로 되돌리고, 모듈이 추가한 주파수 요청만 지움. 최대 주파수와 governor는 바꾸지 않음

## 주의사항

- 모듈은 한 번에 하나만 적재할 수 있습니다. 같은 이름(`cpu_dmc_config`)의 모듈이나 `cpu_dmc_freq`가 이미 올라가 있으면 `config_by_name.sh on`이 실행하지 않습니다.
- 적재해 둔 동안 **누가 실행하든** 이름이 `alvis`인 프로그램을 모두 CPU 4–7로 제한합니다. 공용 기기(altech)에서는 다른 사람이 ALVIS를 실행하지 않는지 먼저 확인하세요. 주파수 설정도 보드 전체에 적용됩니다.
- 이름은 실행 파일 이름 기준입니다(`bash run.sh`처럼 스크립트로 감싸도 최종 실행 파일이 `alvis`면 잡힘). ALVIS를 다른 이름의 실행 파일로 띄우면 잡히지 않습니다.
- exec 직후부터 작업 큐가 적용할 때까지 아주 짧은 순간(보통 1 ms 미만)은 CPU 제한 없이 실행됩니다. 클럭은 그 전부터 고정돼 있습니다.
- ALVIS가 먼저 종료되면 그 자식 프로세스는 init으로 옮겨져 해제할 때 되돌리지 못할 수 있습니다.
- 열 보호 등 다른 제한에 따른 순간 클럭 하락까지 막지는 않습니다. 실험 중 CPU hotplug, cpuset 변경, devfreq 드라이버 unbind를 하지 마세요.
- 아직 보드에서 검증하지 않은 버전입니다. oslab에서 위의 짧은 테스트로 먼저 확인하세요.
