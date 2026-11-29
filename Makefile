CC = mpicc

CFLAGS = -O3 -Wall -Wextra -fopenmp -std=c11 -DUSE_MPI

LDFLAGS = -fopenmp -lm

SRC = src/main.c \
      src/image.c \
      src/gaussian.c \
      src/edge.c \
      src/distributed.c \
      src/grayscale.c \
      src/sharpen.c

TARGET = blur

all:
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean