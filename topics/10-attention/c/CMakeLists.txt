# Module 10: Attention (plain Seq2Seq vs Luong general vs Bahdanau additive), linking nanograd.
add_executable(attention attention.c)
target_link_libraries(attention PRIVATE nanograd)
