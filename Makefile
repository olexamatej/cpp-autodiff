# Author - Matej Olexa (xolexa03)
# Compiler

CC := g++
# Compiler flags
CFLAGS := -std=c++2a -g


SRC_DIR := src
# Source files
SRCS := $(wildcard $(SRC_DIR)/*.cpp)

# Object files
OBJS := $(patsubst $(SRC_DIR)/%.cpp, $(SRC_DIR)/%.o, $(SRCS))

# Header files
HDRS := $(wildcard $(SRC_DIR)/*.h)

# Target executable
TARGET := gradlexa
# Default target
all: $(TARGET)

# Rule to compile object files
%.o: %.cpp $(HDRS)
		$(CC) $(CFLAGS) -c $< -o $@

# Rule to link object files and create the executable
$(TARGET): $(OBJS)
		$(CC) $(CFLAGS) $(OBJS) -o $(TARGET)

# Clean rule
clean:
		rm -f $(OBJS) $(TARGET)

run:
		make
		./gradlexa