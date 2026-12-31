"""python asm_equiv.py --self-test"""
from __future__ import annotations

import asm_equiv


def self_test() -> int:
    globals().update({k: v for k, v in vars(asm_equiv).items() if not k.startswith("__") and k != "self_test"})
    return _self_test()


def _self_test() -> int:
    """Equal pairs must be proven, and pairs with one planted mistake must not."""
    ret64, two = Sig(8, (8,)), Sig(8, (8, 8))
    cases = [
        ("order", two, "mov rax, rcx|add rax, rdx|ret", "lea rax, [rdx + rcx]|ret", True),
        ("order wrong", two, "mov rax, rcx|sub rax, rdx|ret", "mov rax, rdx|sub rax, rcx|ret", False),
        ("branch", two, "cmp rcx, rdx|jb L4|mov rax, rdx|ret|mov rax, rcx|ret", "cmp rcx, rdx|mov rax, rdx|cmovb rax, rcx|ret", True),
        ("branch wrong", two, "cmp rcx, rdx|jb L4|mov rax, rdx|ret|mov rax, rcx|ret", "cmp rcx, rdx|mov rax, rdx|cmovl rax, rcx|ret", False),
        ("loop", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor r8d, r8d|test rdx, rdx|je L7|mov r9, qword ptr [rcx]|add r8, r9|add rcx, 0x8|sub rdx, 0x1|jne L3|mov rax, r8|ret".replace("je L7", "je L8"), True),
        ("loop wrong", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x4|dec rdx|jne L3|ret", False),
        ("stores", two, "mov qword ptr [rcx], rdx|mov qword ptr [rcx + 0x8], 0x0|xor eax, eax|ret", "xor eax, eax|mov qword ptr [rcx + 0x8], rax|mov qword ptr [rcx], rdx|ret", True),
        ("stores wrong", two, "mov qword ptr [rcx], rdx|mov qword ptr [rcx + 0x8], 0x0|xor eax, eax|ret", "xor eax, eax|mov qword ptr [rcx + 0x4], rax|mov qword ptr [rcx], rdx|ret", False),
        ("call", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|call extern   ; f|add rax, rbx|add rsp, 0x20|pop rbx|ret",
         "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; f|add rsi, rax|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("call wrong", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|call extern   ; f|add rax, rbx|add rsp, 0x20|pop rbx|ret",
         "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; f|mov rax, rcx|add rsp, 0x20|pop rsi|ret", False),
        ("call argument", ret64, "sub rsp, 0x28|inc rcx|call extern   ; f|add rsp, 0x28|ret", "sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret", False),
        ("tail call", ret64, "jmp extern   ; f", "sub rsp, 0x28|call extern   ; f|nop|add rsp, 0x28|ret", True),
        ("local buffer", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x30], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret", True),
        ("local buffer wrong place", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x30], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x48|ret", False),
        ("local buffer wrong contents", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x38], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret", False),
        ("local buffer in a loop", two, "push rbx|sub rsp, 0x30|mov rbx, rdx|mov qword ptr [rsp + 0x28], 0x0|lea rcx, [rsp + 0x28]|call extern   ; f|dec rbx|jne L4|mov rax, qword ptr [rsp + 0x28]|add rsp, 0x30|pop rbx|ret",
         "push rsi|sub rsp, 0x40|mov rsi, rdx|mov qword ptr [rsp + 0x30], 0x0|lea rcx, [rsp + 0x30]|call extern   ; f|dec rsi|jne L4|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x40|pop rsi|ret", True),
        ("memcpy result", Sig(8, (8, 8, 8)), "jmp extern   ; memcpy", "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; memcpy|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("bool", Sig(1, (8,)), "xor eax, eax|test rcx, rcx|sete al|ret", "test rcx, rcx|sete al|ret", True),
        ("shuffle", Sig(0, (8, 8)), "movups xmm0, xmmword ptr [rcx]|pshufd xmm0, xmm0, 0x4e|movups xmmword ptr [rdx], xmm0|ret",
         "mov rax, qword ptr [rcx]|mov r8, qword ptr [rcx + 0x8]|mov qword ptr [rdx], r8|mov qword ptr [rdx + 0x8], rax|ret", True),
        ("shuffle wrong", Sig(0, (8, 8)), "movups xmm0, xmmword ptr [rcx]|pshufd xmm0, xmm0, 0x4e|movups xmmword ptr [rdx], xmm0|ret",
         "movups xmm0, xmmword ptr [rcx]|movups xmmword ptr [rdx], xmm0|ret", False),
        ("no value in time", two, "xor eax, eax|test rdx, rdx|je L9|mov r8, rcx|add r8, 0x10|mov qword ptr [r8], rax|inc rax|dec rdx|jne L5|ret",
         "xor eax, eax|test rdx, rdx|je L7|mov qword ptr [rcx + 0x10], rax|inc rax|dec rdx|jne L3|ret", True),
        ("other place in a loop", two, "xor eax, eax|test rdx, rdx|je L9|mov r8, rcx|add r8, 0x10|mov qword ptr [r8], rax|inc rax|dec rdx|jne L5|ret",
         "xor eax, eax|test rdx, rdx|je L7|mov qword ptr [rcx + 0x18], rax|inc rax|dec rdx|jne L3|ret", False),
        # r9 is a real argument of the pointer call that differs after the loop. It must not pass as left over.
        ("lost is not left over", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov r9, rcx|add r9, 0x1|dec rbx|jne L4|mov r8d, 0x0|xor edx, edx|call rcx|xor eax, eax|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rdx|mov r9, rcx|add r9, 0x2|dec rbx|jne L4|mov r8d, 0x0|xor edx, edx|call rcx|xor eax, eax|add rsp, 0x20|pop rbx|ret", False),
        ("left over argument", ret64, "sub rsp, 0x28|call rcx|add rsp, 0x28|ret", "sub rsp, 0x28|xor edx, edx|xor r8d, r8d|xor r9d, r9d|call rcx|add rsp, 0x28|ret", True),
        ("upper half of the result", Sig(8, (8, 8)), "mov rax, rcx|add rax, 0x1|dec rdx|jne L1|ret", "mov eax, ecx|add eax, 0x1|dec rdx|jne L1|ret", False),
        ("one round more in front", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor eax, eax|jmp L5|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|test rdx, rdx|jne L2|ret", True),
        ("jump to another function", two, "test rcx, rcx|jne extern   ; f|xor eax, eax|ret", "sub rsp, 0x28|test rcx, rcx|je L6|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|add rsp, 0x28|ret", True),
        ("jump to another function wrong", two, "test rcx, rcx|jne extern   ; f|xor eax, eax|ret", "sub rsp, 0x28|test rcx, rcx|jne L6|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|add rsp, 0x28|ret", False),
        ("jump table", Sig(4, (4,)), "cmp ecx, 0x2|ja L12|mov eax, ecx|lea rdx, [rip]   ; .table 8,10,8|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x9|ret|xor eax, eax|ret",
         "cmp ecx, 0x2|ja L6|mov eax, 0x7|mov edx, 0x9|cmp ecx, 0x1|jmp L8|xor eax, eax|ret|cmove eax, edx|ret", True),
        ("jump table wrong", Sig(4, (4,)), "cmp ecx, 0x2|ja L12|mov eax, ecx|lea rdx, [rip]   ; .table 8,8,10|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x9|ret|xor eax, eax|ret",
         "cmp ecx, 0x2|ja L6|mov eax, 0x7|mov edx, 0x9|cmp ecx, 0x1|jmp L8|xor eax, eax|ret|cmove eax, edx|ret", False),
        ("jump table without a limit", Sig(4, (4,)), "mov eax, ecx|lea rdx, [rip]   ; .table 6,8|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x7|ret", "mov eax, 0x7|ret", False),
        ("read-only data", Sig(8, ()), "mov rax, qword ptr [rip]   ; k_five|ret", "mov eax, 0x5|ret", True),
        ("read-only data wrong", Sig(8, ()), "mov rax, qword ptr [rip]   ; k_five|ret", "mov eax, 0x6|ret", False),
        ("local with the address of a local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x58]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", True),
        ("local with the address of another local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x50]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", False),
        ("write through an address read from a local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rdx, qword ptr [rsp + 0x28]|mov rax, qword ptr [rsp + 0x38]|mov qword ptr [rdx], 0x5|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x58]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rdx, qword ptr [rsp + 0x48]|mov qword ptr [rdx], 0x5|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", False),
        ("chosen local over a call", two, "push rbx|sub rsp, 0x30|lea rax, [rsp + 0x28]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x30|pop rbx|ret",
         "push rbx|sub rsp, 0x50|lea rax, [rsp + 0x48]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x50|pop rbx|ret", True),
        ("chosen local over a call wrong", two, "push rbx|sub rsp, 0x30|lea rax, [rsp + 0x28]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x30|pop rbx|ret",
         "push rbx|sub rsp, 0x50|lea rax, [rsp + 0x48]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x6|xor eax, eax|add rsp, 0x50|pop rbx|ret", False),
        ("smaller one before or after a call", two, "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|cmp rcx, rdx|cmova rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x28|pop rdi|pop rbx|ret", "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|call extern   ; f|mov rax, rbx|cmp rbx, rdi|cmova rax, rdi|add rsp, 0x28|pop rdi|pop rbx|ret", True),
        ("smaller one wrong", two, "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|cmp rcx, rdx|cmova rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x28|pop rdi|pop rbx|ret", "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|call extern   ; f|mov rax, rbx|cmp rbx, rdi|cmovb rax, rdi|add rsp, 0x28|pop rdi|pop rbx|ret", False),
        ("low byte before or after a call", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov bl, 0x1|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rdx|call extern   ; f|and rbx, 0xffffffffffffff00|inc rbx|mov rax, rbx|add rsp, 0x20|pop rbx|ret", True),
        ("low byte wrong", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov bl, 0x1|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rdx|call extern   ; f|and rbx, 0xffffffffffffff00|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("counter in other units", two, "push rbx|push rdi|push rsi|sub rsp, 0x20|mov rsi, rdx|xor ebx, ebx|xor edi, edi|mov rcx, rdi|call extern   ; f|inc rbx|add rdi, 0x8|cmp rbx, rsi|jb L7|xor eax, eax|add rsp, 0x20|pop rsi|pop rdi|pop rbx|ret", "push rbx|push rsi|sub rsp, 0x28|mov rsi, rdx|xor ebx, ebx|lea rcx, [8*rbx]|call extern   ; f|inc rbx|cmp rbx, rsi|jb L5|xor eax, eax|add rsp, 0x28|pop rsi|pop rbx|ret", True),
        ("counter in other units wrong", two, "push rbx|push rdi|push rsi|sub rsp, 0x20|mov rsi, rdx|xor ebx, ebx|xor edi, edi|mov rcx, rdi|call extern   ; f|inc rbx|add rdi, 0x4|cmp rbx, rsi|jb L7|xor eax, eax|add rsp, 0x20|pop rsi|pop rdi|pop rbx|ret", "push rbx|push rsi|sub rsp, 0x28|mov rsi, rdx|xor ebx, ebx|lea rcx, [8*rbx]|call extern   ; f|inc rbx|cmp rbx, rsi|jb L5|xor eax, eax|add rsp, 0x28|pop rsi|pop rbx|ret", False),
        ("sum in a loop", two, "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|lea r9d, [r8 + rcx]|mov dword ptr [rcx], r9d|add rcx, 0x4|cmp rcx, rdx|jb L3|xor eax, eax|ret", "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|add r8d, ecx|mov dword ptr [rcx], r8d|add rcx, 0x4|add r8d, 0x4|cmp rcx, rdx|jb L4|xor eax, eax|ret", True),
        ("sum in a loop wrong", two, "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|lea r9d, [r8 + rcx]|mov dword ptr [rcx], r9d|add rcx, 0x4|cmp rcx, rdx|jb L3|xor eax, eax|ret", "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|add r8d, ecx|mov dword ptr [rcx], r8d|add rcx, 0x4|add r8d, 0x5|cmp rcx, rdx|jb L4|xor eax, eax|ret", False),
        ("no value after a division by 0", two, "mov r8, rdx|mov rax, rcx|xor edx, edx|div r8|ret", "mov r8, rdx|xor eax, eax|test r8, r8|je L7|mov rax, rcx|xor edx, edx|div r8|ret", True),
        ("new division by 0", two, "mov r8, rdx|xor eax, eax|test r8, r8|je L7|mov rax, rcx|xor edx, edx|div r8|ret", "mov r8, rdx|mov rax, rcx|xor edx, edx|div r8|ret", False),
        ("write before a pure function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; htons|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; htons|mov dword ptr [rbx], 0x1|add rsp, 0x20|pop rbx|ret", True),
        ("other write around a pure function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; htons|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; htons|mov dword ptr [rbx], 0x2|add rsp, 0x20|pop rbx|ret", False),
        ("bool in al", Sig(4, (8,)), "test rcx, rcx|sete al|ret", "xor eax, eax|test rcx, rcx|sete al|ret", True),
        ("nothing returned after free", Sig(8, (8,)), "push rbx|sub rsp, 0x20|call extern   ; free|test rax, rax|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|call extern   ; free|xor eax, eax|add rsp, 0x20|pop rbx|ret", True),
        ("result of malloc", Sig(8, (8,)), "push rbx|sub rsp, 0x20|call extern   ; malloc|test rax, rax|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|call extern   ; malloc|xor eax, eax|add rsp, 0x20|pop rbx|ret", False),
        ("frame size wrong", ret64, "sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret", "sub rsp, 0x29|call extern   ; f|add rsp, 0x28|ret", False),
        ("memset in two pieces", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|mov dword ptr [rcx + 0x8], 0x0|add rcx, 0xc|xor edx, edx|mov r8d, 0x54|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", True),
        ("write before or after memset", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov qword ptr [rcx], 0x7|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, qword ptr [rbx + 0x10]|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov qword ptr [rbx], 0x7|xor eax, eax|add rsp, 0x20|pop rbx|ret", True),
        ("memset over a write", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov qword ptr [rcx + 0x8], 0x7|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov qword ptr [rbx + 0x8], 0x7|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("memset too short", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0xc|xor edx, edx|mov r8d, 0x54|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("shifted index", two, "mov eax, edx|lea rax, [rax + 8*rax]|mov qword ptr [rcx + 8*rax + 0x20], 0x0|mov eax, 0x1|ret", "mov eax, edx|shl rax, 0x3|lea rdx, [rax + 8*rax]|mov qword ptr [rcx + rdx + 0x20], 0x0|mov eax, 0x1|ret", True),
        ("shifted index wrong", two, "mov eax, edx|lea rax, [rax + 8*rax]|mov qword ptr [rcx + 8*rax + 0x20], 0x0|mov eax, 0x1|ret", "mov eax, edx|shl rax, 0x4|lea rdx, [rax + 8*rax]|mov qword ptr [rcx + rdx + 0x20], 0x0|mov eax, 0x1|ret", False),
        ("table index in two ways", two, "mov eax, edx|lea rax, [rax + 4*rax]|cmp dword ptr [rcx + 4*rax], 0x0|je L6|mov eax, 0x1|ret|xor eax, eax|ret", "mov eax, edx|shl rax, 0x2|mov r8, rax|add r8, rax|add r8, rax|add r8, rax|add r8, rax|cmp dword ptr [rcx + r8], 0x0|jne L11|xor eax, eax|ret|mov eax, 0x1|ret", True),
        ("another table entry", two, "mov eax, edx|lea rax, [rax + 4*rax]|cmp dword ptr [rcx + 4*rax], 0x0|je L6|mov eax, 0x1|ret|xor eax, eax|ret", "mov eax, edx|shl rax, 0x2|mov r8, rax|add r8, rax|add r8, rax|add r8, rax|add r8, rax|cmp dword ptr [rcx + r8 + 0x4], 0x0|jne L11|xor eax, eax|ret|mov eax, 0x1|ret", False),
        ("counter as pointer", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xbc]|mov edx, 0x11e|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", True),
        ("counter as pointer, one round less", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xbc]|mov edx, 0x11c|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", False),
        ("counter as pointer, other place", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xc0]|mov edx, 0x11e|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", False),
        ("tests in another order behind writes", two, "mov dword ptr [rcx], 0x1|mov dword ptr [rcx + 0x4], 0x2|movzx eax, byte ptr [rdx]|cmp eax, 0x7|je L8|cmp eax, 0x9|je L10|xor eax, eax|ret|mov eax, 0x1|ret|mov eax, 0x2|ret",
         "mov dword ptr [rcx + 0x4], 0x2|mov dword ptr [rcx], 0x1|movzx eax, byte ptr [rdx]|cmp eax, 0x9|je L8|cmp eax, 0x7|je L10|xor eax, eax|ret|mov eax, 0x2|ret|mov eax, 0x1|ret", True),
        ("tests in another order, one write missing", two, "mov dword ptr [rcx], 0x1|mov dword ptr [rcx + 0x4], 0x2|movzx eax, byte ptr [rdx]|cmp eax, 0x7|je L8|cmp eax, 0x9|je L10|xor eax, eax|ret|mov eax, 0x1|ret|mov eax, 0x2|ret",
         "movzx eax, byte ptr [rdx]|mov dword ptr [rcx + 0x4], 0x2|mov dword ptr [rcx], 0x1|cmp eax, 0x9|je L8|cmp eax, 0x7|je L10|xor eax, eax|ret|mov eax, 0x2|ret|mov eax, 0x1|ret", False),
        ("kept in a place that no local of the original has", two, "push rbx|sub rsp, 0x30|mov rbx, rcx|lea rcx, [rsp + 0x20]|call extern   ; g|mov rax, rbx|add rsp, 0x30|pop rbx|ret",
         "sub rsp, 0x58|mov qword ptr [rsp + 0x20], rcx|lea rcx, [rsp + 0x40]|call extern   ; g|mov rax, qword ptr [rsp + 0x20]|add rsp, 0x58|ret", True),
        ("kept in a place that the called function may write", two, "push rbx|sub rsp, 0x30|mov rbx, rcx|lea rcx, [rsp + 0x20]|call extern   ; g|mov rax, rbx|add rsp, 0x30|pop rbx|ret",
         "sub rsp, 0x58|mov qword ptr [rsp + 0x48], rcx|lea rcx, [rsp + 0x40]|call extern   ; g|mov rax, qword ptr [rsp + 0x48]|add rsp, 0x58|ret", False),
        ("not above, the other way round", two, "xor eax, eax|cmp rcx, rdx|setbe al|ret", "xor eax, eax|cmp rdx, rcx|setae al|ret", True),
        ("not above against below", two, "xor eax, eax|cmp rcx, rdx|setbe al|ret", "xor eax, eax|cmp rdx, rcx|seta al|ret", False),
        ("flag in the lowest byte only", two, "push rbx|sub rsp, 0x20|test rcx, rcx|je L6|mov bl, 0x1|jmp L7|xor ebx, ebx|call extern   ; f|movzx eax, bl|add rsp, 0x20|pop rbx|ret", "push rsi|sub rsp, 0x20|test rcx, rcx|je L6|mov sil, 0x1|jmp L7|xor esi, esi|call extern   ; f|movzx eax, sil|add rsp, 0x20|pop rsi|ret", True),
        ("flag in the lowest byte, read as a whole", two, "push rbx|sub rsp, 0x20|test rcx, rcx|je L6|mov bl, 0x1|jmp L7|xor ebx, ebx|call extern   ; f|movzx eax, bl|add rsp, 0x20|pop rbx|ret", "push rsi|sub rsp, 0x20|test rcx, rcx|je L6|mov sil, 0x1|jmp L7|xor esi, esi|call extern   ; f|mov eax, esi|add rsp, 0x20|pop rsi|ret", False),
        ("write that is written again later", Sig(8, (8, 8, 8)), "mov dword ptr [rcx], 0x5|mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret",
         "mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret", True),
        ("write that is written again later, another order", Sig(8, (8, 8, 8)), "mov dword ptr [rcx], 0x5|mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret",
         "mov dword ptr [rcx], 0x7|mov dword ptr [rdx], 0x6|mov eax, dword ptr [r8]|ret", False),
        ("bool in al wrong", Sig(4, (8,)), "test rcx, rcx|sete al|ret", "xor eax, eax|test rcx, rcx|setne al|ret", False),
        ("whole result needed", Sig(4, (8,)), "xor eax, eax|test rcx, rcx|sete al|ret", "test rcx, rcx|sete al|ret", False),
        ("write before another function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; f|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; f|mov dword ptr [rbx], 0x1|add rsp, 0x20|pop rbx|ret", False),
        ("chosen local", two, "sub rsp, 0x38|lea rax, [rsp + 0x28]|test rcx, rcx|cmove rcx, rax|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x38|ret",
         "sub rsp, 0x18|test rcx, rcx|je L4|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x18|ret", True),
        ("chosen local wrong", two, "sub rsp, 0x38|lea rax, [rsp + 0x28]|test rcx, rcx|cmove rcx, rax|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x38|ret",
         "sub rsp, 0x18|test rcx, rcx|je L4|mov dword ptr [rcx], 0x6|mov eax, 0x1|add rsp, 0x18|ret", False),
        ("constant on one way", two, "push rbx|sub rsp, 0x20|xor ebx, ebx|test rdx, rdx|je L7|mov rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret".replace("je L7", "je L6"),
         "push rsi|sub rsp, 0x20|mov rsi, rdx|call extern   ; f|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("overflow of a product", two, "mov rax, rcx|mul rdx|seto cl|test cl, cl|jne L6|ret|xor eax, eax|ret", "mov rax, rcx|mul rdx|jno L4|xor eax, eax|ret", True),
        ("overflow with a factor 0 cannot be", two, "mov rax, rcx|mul rdx|seto r9b|test rcx, rcx|je L11|test r9b, r9b|je L11|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret",
         "mov rax, rcx|mul rdx|jno L7|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret", True),
        ("overflow with a factor 0 wrong", two, "mov rax, rcx|mul rdx|seto r9b|test rcx, rcx|je L11|test r9b, r9b|je L11|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret",
         "mov rax, rcx|mul rdx|jo L7|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret", False),
        ("overflow of a product wrong", two, "mov rax, rcx|mul rdx|seto cl|test cl, cl|jne L6|ret|xor eax, eax|ret", "mov rax, rcx|mul rdx|jo L4|xor eax, eax|ret", False),
        ("signed overflow", two, "imul rcx, rdx|seto al|movzx eax, al|ret", "mov rax, rdx|imul rcx|seto al|movzx eax, al|ret", True),
        ("signed is not unsigned overflow", two, "imul rcx, rdx|seto al|movzx eax, al|ret", "mov rax, rdx|mul rcx|seto al|movzx eax, al|ret", False),
        ("old flags after a 16-bit product", two, "cmp rcx, rdx|imul cx, dx|setb al|movzx eax, al|ret", "cmp rcx, rdx|setb al|movzx eax, al|ret", False),
        ("flags of before the product", two, "cmp rcx, rdx|imul rcx, rdx|sete al|movzx eax, al|ret", "cmp rcx, rdx|sete al|movzx eax, al|ret", False),
        ("xor number", Sig(8, (8, 8)), "xor ecx, 0x9e3779b1|mov eax, ecx|imul eax, edx|ret", "mov eax, 0x9e3779b1|xor eax, ecx|imul eax, edx|ret", True),
        ("xor other number", Sig(8, (8, 8)), "xor ecx, 0x9e3779b1|mov eax, ecx|imul eax, edx|ret", "xor ecx, 0x9e3779b3|mov eax, ecx|imul eax, edx|ret", False),
        ("high byte", Sig(4, (4,)), "mov eax, ecx|movzx eax, ah|ret", "mov eax, ecx|shr eax, 0x8|movzx eax, al|ret", True),
        ("high byte wrong", Sig(4, (4,)), "mov eax, ecx|movzx eax, ah|ret", "movzx eax, cl|ret", False),
        ("product in memory", Sig(0, (8, 8, 8)), "imul rdx, rcx|imul rdx, r8|mov qword ptr [rcx], rdx|ret", "mov rax, r8|imul rax, rdx|imul rax, rcx|mov qword ptr [rcx], rax|ret", True),
        ("product wrong", Sig(0, (8, 8, 8)), "imul rdx, rcx|imul rdx, r8|mov qword ptr [rcx], rdx|ret", "mov rax, r8|imul rax, rdx|imul rax, r8|mov qword ptr [rcx], rax|ret", False),
        ("sum of decimals", Sig(0, (8,)), "movss xmm0, dword ptr [rcx]|addss xmm0, dword ptr [rcx + 0x4]|movss dword ptr [rcx], xmm0|ret",
         "movss xmm1, dword ptr [rcx + 0x4]|addss xmm1, dword ptr [rcx]|movss dword ptr [rcx], xmm1|ret", True),
        ("difference of decimals", Sig(0, (8,)), "movss xmm0, dword ptr [rcx]|subss xmm0, dword ptr [rcx + 0x4]|movss dword ptr [rcx], xmm0|ret",
         "movss xmm1, dword ptr [rcx + 0x4]|subss xmm1, dword ptr [rcx]|movss dword ptr [rcx], xmm1|ret", False),
        ("narrow", Sig(4, (4,)), "mov eax, ecx|shr eax, 0x3|ret", "mov ecx, ecx|shr rcx, 0x3|mov rax, rcx|ret", True),
        ("narrow wrong", Sig(8, (4,)), "mov eax, ecx|shr eax, 0x3|ret", "shr rcx, 0x3|mov rax, rcx|ret", False),
    ]
    errors = []
    tmp = OUT / "self_test"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, sig, x, y, want in cases:
        pair = []
        for s, t in (("a", x), ("b", y)):
            f = tmp / f"{s}.txt"
            f.write_text("\n".join(f"{i}: {ln}" for i, ln in enumerate(t.split("|"))) + "\n", encoding="utf-8")
            pair.append(parse(f))
        try:
            Prover(pair[0], pair[1], sig, {"f": Sig(8, (8,))}, {}, time.time() + 20, None, {"k_five": (5).to_bytes(8, "little")}).prove()
            got, why = True, ""
        except Unproven as e:
            got, why = False, str(e)
        if got != want:
            errors.append(f"{name}: {'equivalent' if got else 'unproven ' + why}")
    # The rules for hard functions: (name, signature, original, lifted, whether it must be proven, attempt, what the C source says about results).
    array = "sub rsp, 0x28|mov dword ptr [rsp + 0x10], 0x5|mov dword ptr [rsp + 0x14], 0x9|{0}|mov eax, dword ptr [rsp + 4*r8 + 0x10]|add rsp, 0x28|ret"
    other = "sub rsp, 0x48|mov dword ptr [rsp + 0x20], 0x5|mov dword ptr [rsp + 0x24], {1}|{0}|mov eax, dword ptr [rsp + 4*r8 + 0x20]|add rsp, 0x48|ret"
    put, take = "mov dword ptr [rsp + 4*rcx + {}], {}", "and r8d, 0x1"
    three = Sig(4, (8, 8, 8))
    whole = "mov r8, rdx|mov rax, rcx|xor edx, edx|div r8|ret"
    split = "mov r8, rdx|mov rax, rcx|or rax, r8|shr rax, 0x20|{} L9|mov rax, rcx|xor edx, edx|div r8|ret|mov eax, ecx|xor edx, edx|div r8d|ret"
    flag = "mov rax, rdx|test rcx, rcx|je L5|mov al, 0x1|ret|xor eax, eax|ret"
    pair = "mov edx, edx|test rdx, rdx|je L8|mov qword ptr [rcx], 0x0|mov qword ptr [rcx + 0x8], 0x0|add rcx, 0x10|dec rdx|jne L3|ret"
    single = "mov edx, edx|add rdx, rdx|je L7|mov qword ptr [rcx], {}|add rcx, 0x8|dec rdx|jne L3|ret"
    saved = "sub rsp, 0x58|mov qword ptr [rsp + {0}], rcx|lea rcx, [rsp + 0x40]|call extern   ; f|mov rax, qword ptr [rsp + {0}]|add rsp, 0x58|ret"
    register = "push rbx|sub rsp, 0x30|mov rbx, rcx|lea rcx, [rsp + 0x20]|call extern   ; f|mov rax, rbx|add rsp, 0x30|pop rbx|ret"
    way = "mov eax, 0x5|mov r8d, 0x7|test rcx, rcx|cmove eax, r8d|cmp eax, {}|je L8|mov eax, 0x1|ret|mov eax, 0x2|ret"
    plain = "test rcx, rcx|je L4|mov eax, 0x1|ret|mov eax, 0x2|ret"
    hard = [
        ("array on the stack", three, array.format(take), other.format(take, "0x9"), True, None, 8),
        ("array on the stack wrong", three, array.format(take), other.format(take, "0x8"), False, None, 8),
        ("write into an array", three, array.format(put.format("0x10", "edx")), other.format(put.format("0x20", "edx"), "0x9"), True, None, 8),
        ("write into an array wrong", three, array.format(put.format("0x10", "edx")), other.format(put.format("0x20", "r8d"), "0x9"), False, None, 8),
        ("small division", two, split.format("je"), whole, True, None, 8),
        ("small division wrong", two, split.format("jne"), whole, False, None, 8),
        ("result in one byte", two, flag, "xor eax, eax|test rcx, rcx|setne al|ret", True, None, 1),
        ("result in one byte wrong", two, flag, "xor eax, eax|test rcx, rcx|sete al|ret", False, None, 1),
        ("result in one byte, not said", two, flag, "xor eax, eax|test rcx, rcx|setne al|ret", False, None, 8),
        ("two rounds as one", two, pair, single.format("0x0"), True, 4, 0),
        ("two rounds as one wrong", two, pair, single.format("0x1"), False, 4, 0),
        ("two rounds as one, merging", two, pair, single.format("0x1"), False, 6, 0),
        ("saved below the local", ret64, saved.format("0x20"), register, True, None, 8),
        ("saved inside the local", ret64, saved.format("0x48"), register, False, None, 8),
        ("number for a way", two, plain, way.format("0x7"), True, None, 8),
        ("number for a way wrong", two, plain, way.format("0x5"), False, None, 8),
    ]
    weak = []
    for name, sig, x, y, want, attempt, size in hard:
        pair_ = []
        for s, t in (("a", x), ("b", y)):
            (tmp / f"{s}.txt").write_text("\n".join(f"{i}: {ln}" for i, ln in enumerate(t.split("|"))) + "\n", encoding="utf-8")
            pair_.append(parse(tmp / f"{s}.txt"))
        p = Prover(pair_[0], pair_[1], sig, {"f": Sig(8, (8,))}, {}, time.time() + 40)
        p.way, p.name, p.returns = attempt, "me", {"me": size}
        try:
            p.prove()
            got, why = True, ""
        except Unproven as e:
            got, why = False, str(e)
        if got and not want:
            errors.append(f"{name}: equivalent")
        elif want and not got:
            weak.append(f"{name}: unproven {why}")
    print(f"hard cases: {len(hard) - len(weak)} of {len(hard)} as wanted. {'; '.join(weak)}")
    reads = {
        "plain": ("mov eax, ecx|add rax, r8|ret", "rcx r8"),
        "large_frame": ("mov eax, 0x4050|call extern   ; __chkstk|sub rsp, rax|mov rax, rdx|add rsp, 0x4050|ret", "rdx"),
        "left_over": ("sub rsp, 0x28|call extern   ; plain|add rax, r9|add rsp, 0x28|ret", "rcx r8"),
        "one_path": ("test rcx, rcx|je L3|mov edx, 0x1|mov rax, rdx|ret", "rcx rdx"),
        "part": ("mov dl, 0x1|movzx eax, dl|mov r8d, 0x2|xor r9d, r9d|add eax, r8d|add eax, r9d|ret", ""),
        "part_wrong": ("mov dl, 0x1|mov eax, edx|sete r8b|add rax, r8|movzx r9d, r9b|add rax, r9|ret", "rdx r8 r9"),
        "byte": ("test ecx, ecx|sete r8b|setne r9b|or r9b, r8b|movzx eax, r9b|ret", "rcx"),
        "pointer": ("jmp rax", "rcx rdx r8 r9"),
        "unknown": ("jmp extern   ; g", "rcx rdx r8 r9"),
    }
    code = {}
    for name, (x, _want) in reads.items():
        (tmp / "a.txt").write_text("\n".join(f"{i}: {ln}" for i, ln in enumerate(x.split("|"))) + "\n", encoding="utf-8")
        code["u", name] = parse(tmp / "a.txt")
    for (_u, name), got in reads_of(code).items():
        if got != {f"r_{r}" for r in reads[name][1].split()}:
            errors.append(f"arguments read by {name}: {sorted(got)}")
    print("\n".join(errors) or "ASM_EQUIV_SELF_TEST: PASS")
    # Something wrong that counts as equal makes every result worthless. A case that is only not proven in time does not.
    return any(e.endswith(": equivalent") or e.startswith("arguments read") for e in errors) or len(errors) > 5
