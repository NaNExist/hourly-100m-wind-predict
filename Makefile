
run:
	python train_skeleton.py

validate:
	python validate.py
	
clean:
	rm -rf save/*

distclean:
	rm -rf save/*
	rm -rf cache_data/*

config:
	vim _Config_.py
	
.PHONY: run validate clean distclean config
