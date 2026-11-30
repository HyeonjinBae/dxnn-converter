obj-m += cpu_dmc_config.o

KDIR ?= /lib/modules/$(shell uname -r)/build
MODULE_DIR := $(CURDIR)

.PHONY: all clean
all:
	@test -f "$(KDIR)/Makefile" || { echo "Missing matching kernel build tree: $(KDIR)"; exit 1; }
	$(MAKE) -C $(KDIR) M=$(MODULE_DIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(MODULE_DIR) clean
