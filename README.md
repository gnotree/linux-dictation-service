# Linux Dictation Service

A local, open source dictation service for Fedora, Red Hat Enterprise Linux, and Rocky Linux.

This project provides a self-hosted, on-device speech-to-text workflow similar in spirit to Win+H on Windows 11, but built for Linux power users, administrators, and privacy-focused users who want local control, open source transparency, and no cloud dependency.

## Features

- Local speech recognition with Whisper
- Push-to-toggle dictation workflow
- Wayland-friendly text injection with `ydotool`
- User-level `systemd` service support
- Designed for Fedora, RHEL, and Rocky Linux
- No hosted backend
- No external speech API required
- Open source and GitHub-friendly

## Use Cases

- Secure local dictation
- Privacy-focused note taking
- Hands-free terminal and text entry
- Enterprise Linux desktop workflows

## Platform Focus

This project is aimed primarily at:

- Fedora Workstation
- Red Hat Enterprise Linux
- Rocky Linux

## Design Goal

The goal is to provide a Linux-native dictation experience that feels similar to the Windows 11 Win+H workflow, while remaining fully local, self-hosted, and auditable.

## Current Stack

- Python
- OpenAI Whisper
- PyTorch
- ydotool
- systemd user services
- Wayland desktop environments

## Status

Working prototype under active refinement.

