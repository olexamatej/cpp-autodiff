CXX := g++
CXXFLAGS := -std=c++17 -g

TARGET := cpp-autodiff
SOURCES := src/main.cpp src/value.cpp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SOURCES) src/value.hpp
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
