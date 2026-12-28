---
title: "Arch Linux Host & Btrfs Storage"
date: 2026-12-20
updated: 2026-12-24
topic: "linux-sistemas"
doc_type: "runbook"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
services: ["arch-linux", "btrfs"]
tags: [arch, btrfs, storage]
---

# Arch Linux Host & Btrfs Storage

## Btrfs

Para activar la compresión transparente Zstandard en el montaje del subvolumen raíz usamos `compress=zstd:3` en `/etc/fstab`.

```bash
mount -o noatime,compress=zstd:3,subvol=@ /dev/nvme0n1p2 /mnt
btrfs subvolume snapshot -r / /.snapshots/root-2026-12-24
btrfs scrub start /
```

> [!tip] Rendimiento
> `compress=zstd:3` ofrece un equilibrio excelente entre velocidad en SSD NVMe y ahorro de espacio.

## Systemd y Diagnóstico

Consulta los logs del arranque actual con `journalctl -b -p err`. Ver también [[kerberoasting-cpts|Kerberoasting]].
