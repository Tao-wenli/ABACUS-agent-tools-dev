build:
	mv ../deps .
	adam-cli build .
	mv ./deps ../

parse:
	mv ../deps .
	adam-cli parse .
	mv ./deps ../
