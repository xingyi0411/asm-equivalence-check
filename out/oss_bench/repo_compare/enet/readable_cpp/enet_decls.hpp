// Clean C++17 declarations & helper structs for `enet` (0 AI / 0 API).
#pragma once
#include "enet_runtime.hpp"
#include "enet_recovered_types.hpp"

namespace ssere::repo_enet::tu_enet_callbacks {
uint64_t enet_free(uint64_t a1);
uint32_t enet_initialize_with_callbacks(uint32_t a1, uint64_t a2);
uint32_t enet_linked_version();
uint64_t enet_malloc(uint64_t a1);
} // namespace ssere::repo_enet::tu_enet_callbacks

namespace ssere::repo_enet::tu_enet_compress {
uint32_t enet_host_compress_with_range_coder(uint64_t a1);
uint64_t enet_range_coder_compress(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6);
uint64_t enet_range_coder_create();
uint64_t enet_range_coder_decompress(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
void enet_range_coder_destroy(uint64_t a1);
uint32_t enet_symbol_rescale(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
} // namespace ssere::repo_enet::tu_enet_compress

namespace ssere::repo_enet::tu_enet_host {
struct Struct_01743a_a1 {
    uint8_t pad_0[0x10];
    uint32_t field_10;
    uint32_t field_14;
    uint8_t pad_18[0xc];
    uint32_t field_24;
};
static_assert(offsetof(Struct_01743a_a1, field_10) == 0x10, "Struct_01743a_a1.field_10");
static_assert(offsetof(Struct_01743a_a1, field_14) == 0x14, "Struct_01743a_a1.field_14");
static_assert(offsetof(Struct_01743a_a1, field_24) == 0x24, "Struct_01743a_a1.field_24");
void enet_host_bandwidth_limit(Struct_01743a_a1* a1, uint32_t a2, uint32_t a3);
uint64_t enet_host_bandwidth_throttle(uint64_t a1);
void enet_host_broadcast(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t enet_host_channel_limit(uint64_t a1, uint64_t a2);
void enet_host_compress(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t enet_host_connect(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t enet_host_create(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint32_t a5);
void enet_host_destroy(uint64_t a1);
uint32_t enet_host_random(uint64_t a1);
} // namespace ssere::repo_enet::tu_enet_host

namespace ssere::repo_enet::tu_enet_list {
void enet_list_clear(uint64_t a1);
uint64_t enet_list_insert(uint64_t a1, uint64_t a2);
uint64_t enet_list_move(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t enet_list_remove(uint64_t a1);
uint64_t enet_list_size(uint64_t a1);
} // namespace ssere::repo_enet::tu_enet_list

namespace ssere::repo_enet::tu_enet_packet {
uint32_t enet_crc32(uint64_t a1, uint64_t a2);
uint64_t enet_packet_create(uint64_t a1, uint64_t a2, uint64_t a3);
void enet_packet_destroy(uint64_t a1);
uint32_t enet_packet_resize(uint64_t a1, uint64_t a2);
} // namespace ssere::repo_enet::tu_enet_packet

namespace ssere::repo_enet::tu_enet_peer {
uint64_t enet_peer_disconnect(uint64_t a1, uint64_t a2);
uint64_t enet_peer_disconnect_later(uint64_t a1, uint64_t a2);
uint64_t enet_peer_disconnect_now(uint64_t a1, uint64_t a2);
void enet_peer_dispatch_incoming_reliable_commands(uint64_t a1, uint64_t a2, uint64_t a3);
void enet_peer_dispatch_incoming_unreliable_commands(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t enet_peer_has_outgoing_commands(uint64_t a1);
uint64_t enet_peer_on_connect(uint64_t a1);
uint64_t enet_peer_on_disconnect(uint64_t a1);
void enet_peer_ping(uint64_t a1);
uint32_t enet_peer_ping_interval(uint64_t a1, uint32_t a2);
uint64_t enet_peer_queue_acknowledgement(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t enet_peer_queue_incoming_command(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint32_t a5, uint32_t a6);
uint64_t enet_peer_queue_outgoing_command(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint32_t a5);
uint64_t enet_peer_receive(uint64_t a1, uint64_t a2);
uint64_t enet_peer_reset(uint64_t a1);
uint64_t enet_peer_reset_queues(uint64_t a1);
uint32_t enet_peer_send(uint64_t a1, uint32_t a2, uint64_t a3);
uint64_t enet_peer_setup_outgoing_command(uint64_t a1, uint64_t a2);
uint32_t enet_peer_throttle(uint64_t a1, uint32_t a2);
uint64_t enet_peer_throttle_configure(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
struct Struct_f2476b_a1 {
    uint8_t pad_0[0xac];
    uint32_t field_ac;
    uint32_t field_b0;
    uint32_t field_b4;
};
static_assert(offsetof(Struct_f2476b_a1, field_ac) == 0xac, "Struct_f2476b_a1.field_ac");
static_assert(offsetof(Struct_f2476b_a1, field_b0) == 0xb0, "Struct_f2476b_a1.field_b0");
static_assert(offsetof(Struct_f2476b_a1, field_b4) == 0xb4, "Struct_f2476b_a1.field_b4");
uint32_t enet_peer_timeout(Struct_f2476b_a1* a1, uint32_t a2, uint32_t a3, uint32_t a4);
} // namespace ssere::repo_enet::tu_enet_peer

namespace ssere::repo_enet::tu_enet_proto {
uint32_t enet_host_check_events(uint64_t a1, uint64_t a2);
uint32_t enet_host_flush(uint64_t a1);
uint32_t enet_host_service(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t enet_protocol_check_outgoing_commands(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t enet_protocol_command_size(uint32_t a1);
uint32_t enet_protocol_dispatch_incoming_commands(uint64_t a1, uint64_t a2);
uint32_t enet_protocol_remove_sent_reliable_command(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t enet_protocol_send_outgoing_commands(uint64_t a1, uint64_t a2, uint64_t a3);
} // namespace ssere::repo_enet::tu_enet_proto

namespace ssere::repo_enet::tu_enet_win {
uint32_t enet_address_get_host(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t enet_address_get_host_ip(const uint32_t* a1, uint64_t a2, uint64_t a3);
uint32_t enet_address_set_host(uint64_t a1, uint64_t a2);
uint32_t enet_address_set_host_ip(uint64_t a1, uint64_t a2);
uint32_t enet_deinitialize();
uint32_t enet_host_random_seed();
uint32_t enet_initialize(uint64_t a1);
uint64_t enet_socket_accept(uint64_t a1, uint64_t a2);
uint32_t enet_socket_bind(uint64_t a1, uint64_t a2);
struct Struct_21d1f2_a2 {
    uint32_t field_0;
    uint16_t field_4;
};
static_assert(offsetof(Struct_21d1f2_a2, field_0) == 0x0, "Struct_21d1f2_a2.field_0");
static_assert(offsetof(Struct_21d1f2_a2, field_4) == 0x4, "Struct_21d1f2_a2.field_4");
uint32_t enet_socket_connect(uint64_t a1, const Struct_21d1f2_a2* a2);
uint64_t enet_socket_create(uint32_t a1);
void enet_socket_destroy(uint64_t a1);
uint32_t enet_socket_get_address(uint64_t a1, uint64_t a2);
uint32_t enet_socket_get_option(uint64_t a1, uint32_t a2, uint64_t a3);
uint32_t enet_socket_listen(uint64_t a1, uint64_t a2);
uint32_t enet_socket_receive(uint64_t a1, uint64_t a2, uint64_t a3, uint32_t a4);
uint32_t enet_socket_send(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t enet_socket_set_option(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t enet_socket_shutdown(uint64_t a1, uint64_t a2);
uint32_t enet_socket_wait(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t enet_socketset_select(uint64_t a1, uint64_t a2, uint64_t a3, uint32_t a4);
uint32_t enet_time_get();
uint32_t enet_time_set(uint64_t a1);
} // namespace ssere::repo_enet::tu_enet_win

