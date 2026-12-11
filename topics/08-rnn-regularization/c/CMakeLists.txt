# Module 08: the bit-exact 2-layer stacked LSTM regularization toy (none, naive,
# Zaremba non-recurrent dropout, Gal & Ghahramani variational dropout), linking nanograd.
add_executable(rnn_reg rnn_reg.c)
target_link_libraries(rnn_reg PRIVATE nanograd)
