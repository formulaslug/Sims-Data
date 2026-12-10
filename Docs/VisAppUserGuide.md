# Guide to Using the Visualization App

## Table of Contents

1. [Confirm Starting Point](#csp)
1. [Creating Visualizations](#cv)
1. [Configure Graph Menu](#cgm)
1. [Adding/Removing/Copying Graphs and Tabs](#arcgt)
1. [Linking axes](#la)
1. [Composite Columns](#cc)
1. [Templates](#t)

<h2 id="csp"> Confirm Starting Point </h2>

From here on, I will assume you have the app set up and know how to open fs-data with it. If not, please read docs here: [Working with Data Guided Tutorial](https://docs.google.com/document/d/1fXtMaIGgqK7LRSw-RAbcLF3SFaJuD-BbDGAG_nCto8I/edit?usp=sharing). It should look like this.

![Visualization App In its basic open state with fs-data opened](refs/vpapp_base.png)

<h2 id="cv"> Creating Visualizations </h2>

On the left, you will find a columns tab and a files tab. The files tab lets you see all parquet files in the open directories. It is designed for use with fs-data but should work with any parquet files in any directory on your computer. It will provide a warning but you can ignore it if that is your intention.

The columns tab displays all the columns currently present in the parquet file along with the columns added by the script section which we will get to later. The easiest way to add to a graph is to search for a set of columns and drag them from the list of columns onto the graph you want to add them to. You can also select multiple columns by shift/ctrl clicking them before dragging them onto the graph.

The other way to add columns is by opening the configure graph menu by right-clicking on the graph.

<h2 id="cgm"> Configure Graph Menu </h2>

This menu is openable by right-clicking on a graph and clicking configure graph. In this menu you can set the title, graph type, other settings related to graph type like point size for scatter plot and perspective for 3d scatter plot, the x column to use, the y columns to use, the z column where applicable, scales, and a multitude of other settings. I will go through each one:

1. ```Title:``` 
    Sets the title of the graph at the top for screenshotting, saving, and clarity
1. ```Graph type:``` 
    Selects the type of graph. Data is preserved when switching between graph types (scatter and line for example). This changes the other settings available so these are documented for each case below:
    1. When using a scatter plot, you have access to the ```point size``` which is the size of the dot you draw on the graph.
    1. When using a line plot there are no other options.
    1. When using a 3d scatter plot you have access to a few new functions:
        1. ```point size:``` same as scatter plot
        1. ```3D view:``` switches between perspective and isometric view. Perspective has a vanishing point while isometric lets you see a face head-on.
        1. ```Z column:``` as this is a 3D graph, this lets you select the third axis. You can set a scale, offset, or do any other basic arithmetic in the box to the right.
        1. ```Z label:``` the label for the z-axis.
1. ```X column:``` The column associated with the x-axis. By default this will be ```Time``` but you can change it easily. You can perform basic arithmetic on a column in the box to the right. For example if you want to change the scale to milliseconds from seconds you can type ```* 1000``` and that will do it.
1. ```X label:``` The label for the x column. This can also be disabled with a checkbox below the y label. You can also add upper and lower bounds manually with the boxes on the right.
1. ```Y label:``` Same as ```X label```.
1. ```Y lines section:```
    Each line in this section is a line on the graph with respect to x or x/z if 3d.
    1. Select a column in the dropdown. This is equivalent to a ```Y column```.
    1. Set a label for the column in the box to the right.
    1. In the box that is a 1 with an up and down arrow, you can set a rolling average across the data to smooth it. 1 performs no rolling average and is the default. This only works on 2d graphs.
    1. You can perform similar arithmetic in the box with ```e.g. / 1000 + 2``` in it as in the ```X column``` or ```Z column```.
    1. The colored square can be used to either pick from the default matplotlib set of 20 colors or to set a custom color of your choosing for the line.

Here are most of these features in action:

![Configuration menu for a graph with a title, scatter plot with pt size 1, and power and current graphed with respect to rpm](refs/vpapp_config_menu_full.png)

<h2 id="arcgt"> Adding/Removing/Copying Graphs and Tabs </h2>

Additional graphs can be added with the + buttons found along the bottom and right side of the window. You can remove a column or row by right-clicking a graph in that column or row and selecting the respective delete button. You can copy an entire graph or just its y-columns in the right-click menu as well. If you copy a graph, it will overwrite the graph you copy it to. If you copy columns, they will be added to the columns already found on the graph you copy them to. You can also clear a graph with a button found in the right-click menu. You can also duplicate a tab from its right-click menu for each tab. Double-click a tab to rename it. These actions can be undone/redone with ```ctrl + z``` and ```ctrl + y```.

<h2 id="la"> Linking axes </h2>

Sometimes you want to zoom in on a graph and for all the other graphs to do the same. Sometimes they also have different y scales so you don't want them to scale exactly in the same way. This is why we have x and y links! If you click on the ```Links``` button in the top right, it will alter the files and columns menu to be ```+x link``` and ```+y link``` buttons. If you create one, you can then select graphs by clicking on them to either add them or remove them from the link. If two graphs are linked on an axis, updating one of their bounds, either in the configuration menu or by zooming with your cursor, will update all of the bounds of the graphs that are linked. Overlapping sets of links will automatically be compressed down to the minimum required number of links upon closing the menu. These actions can be undone/redone with ```ctrl + z``` and ```ctrl + y```.

<h2 id="cc"> Composite Columns </h2>

Sometimes you want a column that is a sum or product of other columns. Sometimes you want to filter them or integrate them or derive them. This is what the menu opened by clicking the ```Script``` button in the top right is for! Opening it will show you an area where you can type and another list of columns. The list of columns is to make your scripting experience better. In it you can search for available columns, including ones created by scripting, and click on them to copy their name for pasting into the scripting box. In the scripting box, you can define new columns by typing things like:
```
power = SME_TEMP_BusCurrent * SME_TEMP_DC_Bus_V
energy = integral(power, Time)
torque = SME_THROTL_TorqueDemand / 32767 * 180
speed = SME_TRQSPD_Speed * 12/39 * 0.216 * 3.1415 * 2 / 60
acceleration = derivative(speed, Time)
tractive_impedance = (BATT_POWER_PACK_VOLTAGE - SME_TEMP_DC_Bus_V) / SME_TEMP_DC_Bus_V
tractive_voltage_drop = (BATT_POWER_PACK_VOLTAGE - SME_TEMP_DC_Bus_V)
```

These new columns are available for graphing. If you type something incorrectly, you'll get an error when you save or close the box, telling you which line failed and why. Broken lines won't create their columns properly but will not prevent other lines from working. Existing functions include:
1. integral(column 1, with respect to column 2)
1. derivative(column 1, with respect to column 2)
1. lowpass(column, fraction of frequencies to set to 0)
1. highpass(column, fraction of frequencies to set to 0)
1. bandpass(column, lower fraction, upper fraction)

As these will likely evolve and may not be kept up to date, a full list can be found where they are implemented in [colscript.py](../Data/FSLib/colscript.py)

<h2 id="t"> Templates </h2>

![Picture showing the templating options available like saving and loading that you can reach if you click the file menu in the top left](refs/vpapp_template_options.png)

Templating is a feature to make graphs easily saveable and copyable between users. There are seven options in the file menu in the top left.
1. ```Load template:``` Opens a file menu where you can find an appropriate json file (will provide an error if the format doesn't match). When the right type of file is opened, it will add an additional tab to your app with the graphs that have been added.
1. ```Load template folder:``` Same as load template but can load an entire folder of templates at once. May take some time upon opening each for the graphs to be generated depending on data quantity.
1. ```Replace tabs with template:``` Same as load template but closes all your current tabs.
1. ```Replace tabs with template folder:``` Same as load template folder but closes all your current tabs.
1. ```Save template:``` If you've opened and edited a template, this will save your changes to that template file. Good for editing templates. This can also be accomplished with ```ctrl + s```.
1. ```Save template as:``` Save a template you've created or edited to a new file.
1. ```Save all templates:``` Save all the templates you currently have open to a folder of your choosing.