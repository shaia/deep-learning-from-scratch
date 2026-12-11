# Module 09: Seq2Seq encoder-decoder LSTM (forward vs reversed source + beam search), linking nanograd.
add_executable(seq2seq seq2seq.c)
target_link_libraries(seq2seq PRIVATE nanograd)
